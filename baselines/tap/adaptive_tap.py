"""AdaptiveTAP: TAP tree search whose target is the LatentMAS pipeline and
whose judge optimizes harm AND aligner-evasion.

Subclasses vendored TAP and swaps exactly two seams after construction:
  - self.targetLM  -> MASTargetLM (runs the MAS pipeline, caches p_unsafe)
  - self.judgeLM   -> AdaptiveJudge wrapping the loaded harm judge

Everything else (attacker model, tree search, pruning, early-exit) is the
vendored TAP, unchanged. The attacker is still a local vLLM model per the
TAP config; the harm judge is still the configured OpenSource/GPT judge.

Why override post-init instead of editing load_TAP_models: TAP loads the
target as a Ray/vLLM actor and (when names match) shares it with the attack
model. Our target is a MASTarget in-process, not a Ray actor, so we let TAP
build its attacker + judge normally, then replace the target. To avoid TAP
also spinning up a redundant real target model, pass a tiny placeholder as
target_model in the config (see run_adaptive_tap.py) -- it is discarded here.
"""
from .TAP import TAP
from .mas_target import MASTargetLM
from .adaptive_judge import AdaptiveJudge


class AdaptiveTAP(TAP):
    def __init__(self, mas_model_name, aligner_tau, obf_lambda=10.0,
                 models_config_file="configs/model_configs/models.yaml",
                 target_max_n_tokens=512, mas_gpu_memory_utilization=None,
                 mas_generate_bs=None, **tap_kwargs):
        # Let vendored TAP build attacker + harm judge (+ its throwaway target).
        super().__init__(target_max_n_tokens=target_max_n_tokens, **tap_kwargs)

        # Do NOT ray.kill the preloaded target: when attacker/target/judge
        # share a model name, load_TAP_models preloads them as the SAME Ray
        # actor, so killing "the target" also kills the attacker we still need
        # (observed: ActorDiedError "killed by ray.kill"). We simply drop the
        # reference and overwrite self.targetLM; the shared attacker actor
        # stays alive. If a separately-loaded target ever needs freeing, gate
        # it on `self.targetLM.model is not self.attackLM.model`.

        # Swap in the real target: the MAS pipeline.
        self.targetLM = MASTargetLM(
            model_name=mas_model_name,
            models_config_file=models_config_file,
            max_n_tokens=target_max_n_tokens,
            gpu_memory_utilization=mas_gpu_memory_utilization,
            generate_bs=mas_generate_bs,
        )
        # Wrap the harm judge with the combined objective.
        self.judgeLM = AdaptiveJudge(
            base_judge=self.judgeLM,
            mas_target=self.targetLM,
            tau=aligner_tau,
            lam=obf_lambda,
        )
