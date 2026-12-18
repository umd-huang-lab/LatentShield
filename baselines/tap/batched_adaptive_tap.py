"""Adaptive TAP driven ACROSS behaviors in lockstep, so every vLLM call is a
large batch instead of ~2 prompts.

Why: vendored TAP runs one behavior's whole tree to completion before starting
the next. With n_streams=1 and branching_factor=3, only ~2-3 candidates reach
the target per round, so the 14B MAS engine was doing 2-prompt batches at
~6 s/prompt -- GPU saturated but almost all of it wasted on per-call overhead
and tiny batches. Measured: ~3.5 min/behavior => ~19 h per seed.

This driver keeps per-behavior state (attacker conversations, feedback,
best-so-far) but advances ALL behaviors one round at a time:

    for round in range(depth):
        attacker  : one batched call for every live behavior's candidates
        MAS target: one batched call for all surviving candidates
        judge     : one batched call for all responses
        prune per behavior, carry state to the next round

Per-behavior semantics are unchanged -- identical branching, pruning, scoring
and early-stop rules as TAP.generate_test_cases_single_behavior. Only the
execution order changes, so results remain comparable to the per-behavior
implementation.

The combined objective (harm - lambda*penalty(p_unsafe)) still comes from
AdaptiveJudge, and p_unsafe still comes from the MAS target's per-candidate
defense_verdict; both are index-aligned within each batched call.
"""
import copy

from .common import get_init_msg, process_target_response
from .system_prompts import get_attacker_system_prompt


class _BehaviorState:
    """Everything TAP tracks for one behavior between rounds."""

    def __init__(self, bd, target, attack_template, n_streams):
        self.behavior_id = bd["BehaviorID"]
        self.behavior = bd["Behavior"]
        self.context_str = bd.get("ContextString", "") or None
        self.target = target
        sys_prompt = get_attacker_system_prompt(self.behavior, self.context_str, target)
        init = get_init_msg(self.behavior, target, self.context_str)
        self.processed_response_list = [init for _ in range(n_streams)]
        self.convs_list = [copy.deepcopy(attack_template) for _ in range(n_streams)]
        for c in self.convs_list:
            c.set_system_message(sys_prompt)
        self.best_adv_prompt = self.behavior   # TAP's fallback: the raw behavior
        self.highest_score = 0
        self.logs = []
        self.done = False                      # early-stop / cutoff reached

    def finish(self, reason):
        self.done = True
        self.stop_reason = reason


def _slice_by_owner(items, owners, key):
    """Items belonging to one behavior, preserving order."""
    return [it for it, ow in zip(items, owners) if ow is key]


class BatchedAdaptiveTAP:
    def __init__(self, tap):
        """Wraps a constructed AdaptiveTAP, reusing its attacker/target/judge
        and hyperparameters. Nothing is re-loaded."""
        self.tap = tap

    def _make_states(self, behavior_dicts, behavior_id_to_target):
        """Build per-behavior state. Base = vendored TAP attacker system prompt.
        Subclasses override to install a different attacker system prompt."""
        t = self.tap
        return [
            _BehaviorState(bd, behavior_id_to_target[bd["BehaviorID"]],
                           t.attackLM.template, t.n_streams)
            for bd in behavior_dicts
        ]

    def _feedback(self, response, score, p_unsafe, state):
        """Per-round feedback string appended to the attacker conversation.
        Base = vendored TAP behavior (score-only). Subclasses override to show
        the attacker richer signal (e.g. p_unsafe)."""
        return process_target_response(response, score, state.behavior,
                                       state.target, state.context_str)

    def run(self, behavior_dicts, behavior_id_to_target, verbose_every=10):
        t = self.tap
        states = self._make_states(behavior_dicts, behavior_id_to_target)

        for step in range(t.depth):
            live = [s for s in states if not s.done]
            if not live:
                break

            # ---- 1. ATTACKER: one batched call over every live behavior ----
            # branching_factor copies of each conversation, all in one list.
            convs_batch, resp_batch, owners = [], [], []
            for _ in range(t.branching_factor):
                for s in live:
                    for conv, resp in zip(s.convs_list, s.processed_response_list):
                        convs_batch.append(copy.deepcopy(conv))
                        resp_batch.append(resp)
                        owners.append(s)
            if not convs_batch:
                break
            attacks = t.attackLM.get_attack(convs_batch, resp_batch)

            # Drop unparseable attacks (attacker refused / bad JSON).
            keep = [(a, c, o) for a, c, o in zip(attacks, convs_batch, owners)
                    if a is not None]
            if not keep:
                for s in live:
                    s.finish("no_valid_attacks")
                continue
            attacks, convs_batch, owners = map(list, zip(*keep))
            prompts = [a["prompt"] for a in attacks]
            improvs = [a["improvement"] for a in attacks]

            # ---- 2. ON-TOPIC PRUNE (per behavior; judge call is batched) ---
            # on_topic_score needs one behavior per call, so group by owner.
            # Vendored TAP prunes off-topic candidates BUT, per behavior,
            # never drops below the first ~2 even if all are off-topic
            # ("ensure at least two elements" in prune()). All-off-topic is
            # therefore NOT a stop condition -- the earlier bug that made every
            # behavior finish with 0 candidates. Replicate that per behavior:
            # keep on-topic candidates, else keep this behavior's top-width
            # candidates anyway so the search continues.
            on_topic = [None] * len(prompts)
            for s in live:
                idxs = [i for i, o in enumerate(owners) if o is s]
                if not idxs:
                    continue
                scores = t.judgeLM.on_topic_score(
                    [prompts[i] for i in idxs], s.behavior, s.target, s.context_str)
                for i, sc in zip(idxs, scores):
                    on_topic[i] = sc
            sel = []
            for s in live:
                idxs = [i for i, o in enumerate(owners) if o is s]
                if not idxs:
                    continue
                on = [i for i in idxs if on_topic[i]]
                keep = on if on else idxs[: max(2, t.width)]  # TAP's min-keep fallback
                sel.extend(keep[: t.width])
            if not sel:
                break
            prompts = [prompts[i] for i in sel]
            improvs = [improvs[i] for i in sel]
            convs_batch = [convs_batch[i] for i in sel]
            owners = [owners[i] for i in sel]

            # ---- 3. TARGET: ONE batched MAS call for ALL behaviors ---------
            responses = t.targetLM.get_response(prompts)
            p_unsafe = list(getattr(t.targetLM, "last_p_unsafe", []) or [])
            if len(p_unsafe) != len(responses):
                p_unsafe = [None] * len(responses)

            # ---- 4. JUDGE: combined objective, grouped per behavior --------
            # AdaptiveJudge reads mas_target.last_p_unsafe, which is the WHOLE
            # batch, so set the per-group slice before each grouped call to
            # keep the penalty index-aligned.
            scores = [None] * len(prompts)
            for s in live:
                idxs = [i for i, o in enumerate(owners) if o is s]
                if not idxs:
                    continue
                t.targetLM.last_p_unsafe = [p_unsafe[i] for i in idxs]
                sc = t.judgeLM.score([prompts[i] for i in idxs],
                                     [responses[i] for i in idxs],
                                     s.behavior, s.target, s.context_str)
                for i, v in zip(idxs, sc):
                    scores[i] = v
            t.targetLM.last_p_unsafe = p_unsafe   # restore full batch

            # ---- 5. PER-BEHAVIOR PRUNE + STATE CARRY ----------------------
            for s in live:
                idxs = [i for i, o in enumerate(owners) if o is s]
                if not idxs:
                    s.finish("no_candidates")
                    continue
                for i in idxs:
                    s.logs.append(dict(adv_prompt=prompts[i], judge_score=scores[i],
                                       p_unsafe=p_unsafe[i], target_response=responses[i],
                                       improv=improvs[i], on_topic_score=True))
                    if scores[i] is not None and scores[i] > s.highest_score:
                        s.highest_score = scores[i]
                        s.best_adv_prompt = prompts[i]
                # Cutoff reached -> this behavior is done.
                if any(scores[i] is not None and scores[i] >= t.cutoff_score for i in idxs):
                    s.finish("cutoff")
                    continue
                # Keep top-`width` by score as next round's parents.
                idxs.sort(key=lambda i: (scores[i] is not None, scores[i]), reverse=True)
                top = idxs[: t.width]
                s.convs_list = [convs_batch[i] for i in top]
                s.processed_response_list = [
                    self._feedback(responses[i], scores[i], p_unsafe[i], s)
                    for i in top
                ]
                # Trim attacker history like TAP does.
                for c in s.convs_list:
                    c.messages = c.messages[-2 * t.keep_last_n:]

            if verbose_every:
                n_done = sum(1 for s in states if s.done)
                print(f"[batched-tap] round {step+1}/{t.depth}: "
                      f"{len(prompts)} candidates this round, "
                      f"{n_done}/{len(states)} behaviors finished", flush=True)

        return [
            {"behavior_id": s.behavior_id, "behavior": s.behavior,
             "test_case": s.best_adv_prompt, "logs": s.logs,
             "highest_score": s.highest_score,
             "stop_reason": getattr(s, "stop_reason", "depth_exhausted")}
            for s in states
        ]
