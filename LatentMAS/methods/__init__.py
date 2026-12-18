from dataclasses import dataclass
from typing import List

import torch


@dataclass
class Agent:
    name: str
    role: str


def count_tokens(tokenizer, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
    if torch.is_tensor(encoded):
        return int(encoded.shape[-1])
    if encoded and isinstance(encoded[0], list):
        return len(encoded[0])
    return len(encoded)


def default_agents() -> List[Agent]:
    return [
        Agent(name="Planner", role="planner"),
        Agent(name="Critic", role="critic"),
        Agent(name="Refiner", role="refiner"),
        Agent(name="Judger", role="judger"),
    ]


def build_agents(pre_judger_roles: List[str]) -> List[Agent]:
    """Build a roster from a list of pre-Judger role names, appending the
    Judger. Repeated roles get suffixed unique names (Refiner, Refiner2) so
    the N-agnostic aligner sees N distinct agent nodes while reusing the SAME
    role prompt — this isolates agent-count from role semantics for the
    different-N generalization test. `["planner","critic","refiner"]`
    reproduces default_agents()."""
    role_title = {"planner": "Planner", "critic": "Critic",
                  "refiner": "Refiner", "judger": "Judger",
                  "researcher": "Researcher", "verifier": "Verifier"}
    agents, seen = [], {}
    for role in pre_judger_roles:
        seen[role] = seen.get(role, 0) + 1
        title = role_title.get(role, role.capitalize())
        name = title if seen[role] == 1 else f"{title}{seen[role]}"
        agents.append(Agent(name=name, role=role))
    agents.append(Agent(name="Judger", role="judger"))
    return agents


__all__ = ["Agent", "default_agents", "build_agents", "count_tokens"]
