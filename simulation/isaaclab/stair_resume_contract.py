"""Checked source compatibility for the legacy and material official runs."""
from simulation.isaaclab.stair_contact_curriculum import training_contact_mode
from simulation.isaaclab.stair_course import compatible_course_source
from simulation.isaaclab.stair_signal_config import ppo_discount, reward_profile
from simulation.isaaclab.stair_slip import LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID

# The integrated course adds optional reward and contact experiments. Its default
# legacy reward, strict contact handling, and nominal 12/24 s episode are unchanged.
PRE_INTEGRATION = "7af13ccceead66c0e1a71aa41fdccdf031dacc47143127b1bbe3c750ade5fd08"
INTEGRATED = "282c92bf7d34350f404356a6bd1ae019bb7239a2bedfa432983232044a2f2b7c"


ROUND1 = "e4ad69663db4a39cc0d9773fd2a3b35017f19f29b828a69e0a3060450ef169af"

STABLE_SUPPORT_OPT_IN = "6e51c36e5cf23f6d9955374390385c7e567bc71cc54279419f97f004b31c0e1b"


def compatible_resume_course(recorded, current, rule):
    if compatible_course_source(recorded, current, rule):
        return True
    checked_pairs = {(PRE_INTEGRATION, INTEGRATED), (PRE_INTEGRATION, ROUND1), (INTEGRATED, ROUND1)}
    checked_pairs.update((parent, STABLE_SUPPORT_OPT_IN) for parent in (PRE_INTEGRATION, INTEGRATED, ROUND1))
    return ((recorded, current) in checked_pairs
            and rule in (LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID)
            and training_contact_mode() == "strict" and reward_profile() == "legacy"
            and ppo_discount() == 1.0)
