"""Optional per-host reward cap for native CybORG CIA scenarios."""

from CybORG.Shared.BlueRewardMachine import BlueRewardMachine
from CybORG.Simulator.Actions.AbstractActions.Impact import Impact
from CybORG.Simulator.Actions.GreenActions import GreenAccessService, GreenLocalWork

from jaxborg.scenarios.cc4.topology_roles import ROLE_AUTH, ROLE_DB, ROLE_WEB


class CiaHostRewardMachine(BlueRewardMachine):
    def __init__(self, agent_name, role_map, penalty_cap):
        super().__init__(agent_name)
        self.cia_hosts = {host for host, role in role_map.items() if role in (ROLE_AUTH, ROLE_DB, ROLE_WEB)}
        self.penalty_cap = penalty_cap

    def calculate_reward(self, current_state, action_dict, agent_observations, done, state):
        untagged_actions = {}
        reward = 0.0
        for agent, actions in action_dict.items():
            if not actions:
                continue
            action = actions[0]
            if isinstance(action, Impact):
                hostname = action.hostname
            elif isinstance(action, (GreenLocalWork, GreenAccessService)):
                hostname = state.ip_addresses[action.ip_address]
            else:
                untagged_actions[agent] = actions
                continue
            if hostname in self.cia_hosts:
                # Let the stock scorer decide whether this event counts
                # (success, active sessions, etc.), then cap it individually.
                event_reward = super().calculate_reward(
                    current_state, {agent: actions}, agent_observations, done, state
                )
                reward += max(event_reward, -self.penalty_cap)
            else:
                untagged_actions[agent] = actions
        return reward + super().calculate_reward(current_state, untagged_actions, agent_observations, done, state)


def configure_cia_host_rewards(env, role_map, penalty_cap):
    """Install the episode's host cap after reset; None restores stock scoring."""
    calculators = env.unwrapped.environment_controller.team_reward_calculators["Blue"]
    for name, calculator in calculators.items():
        if penalty_cap is None and not isinstance(calculator, CiaHostRewardMachine):
            continue
        if isinstance(calculator, BlueRewardMachine):
            calculators[name] = (
                CiaHostRewardMachine(calculator.agent_name, role_map, penalty_cap)
                if penalty_cap is not None
                else BlueRewardMachine(calculator.agent_name)
            )
