"""Native CybORG opponents from Kazeminajafabadi et al., doi:10.1016/j.artint.2026.104606."""

from CybORG.Agents import DiscoveryFSRed, FiniteStateRedAgent, RandomSelectRedAgent
from CybORG.Simulator.Actions import Sleep

from jaxborg._vendor.multi_adversary_cage4.FSMultipleSwitchAgent1 import FSMultipleSwitchAgent1
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentCombined import FSRedAgentCombined
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentDegrader import FSRedAgentDegrader
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentFailureTracker import FSRedAgentFailureTracker
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentImpacter import FSRedAgentImpacter
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentTargetA import FSRedAgentTargetA
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentTargetAOperational import FSRedAgentTargetAOperational
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentTargetARestricted import FSRedAgentTargetARestricted
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentTargetB import FSRedAgentTargetB
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentTargetBOperational import FSRedAgentTargetBOperational
from jaxborg._vendor.multi_adversary_cage4.FSRedAgentTargetBRestricted import FSRedAgentTargetBRestricted


class ImpacterSwitch(FSMultipleSwitchAgent1):
    """Figure 7. ImpacterSwitchFSRandom is referenced but missing upstream."""

    # Use the stock observation loop and the release's two selection methods.
    # Switching retains a single agent's FSM state, including pending actions.
    get_action = FiniteStateRedAgent.get_action

    def _choose_host_and_action(self, action_space, host_options):
        if 200 <= self.step < 400:
            return super()._choose_host_and_action(action_space, host_options)
        return self._choose_host_and_action_Impacter(action_space, host_options)


class IntermittentFSM(FiniteStateRedAgent):
    """Appendix C. Upstream SleepSwitchFSRandom returns None on its first turn."""

    def _choose_host_and_action(self, action_space, host_options):
        if self.step % 10 >= 5:
            return None, Sleep()
        return super()._choose_host_and_action(action_space, host_options)


OOD_AGENTS = {
    "discovery": DiscoveryFSRed,
    "random": RandomSelectRedAgent,
    # Table 1 IDs 1–10 and the released four-phase switching agent.
    "combined": FSRedAgentCombined,
    "degrader": FSRedAgentDegrader,
    "failure_tracker": FSRedAgentFailureTracker,
    "impacter": FSRedAgentImpacter,
    "target_a": FSRedAgentTargetA,
    "target_a_operational": FSRedAgentTargetAOperational,
    "target_a_restricted": FSRedAgentTargetARestricted,
    "target_b": FSRedAgentTargetB,
    "target_b_operational": FSRedAgentTargetBOperational,
    "target_b_restricted": FSRedAgentTargetBRestricted,
    "switching_four_phase": FSMultipleSwitchAgent1,
    # The remaining paper schedules use the adapters above.
    "switching_impacter": ImpacterSwitch,
    "switching_intermittent": IntermittentFSM,
}
