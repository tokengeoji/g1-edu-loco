"""Checked source compatibility for the legacy and material official runs."""
from simulation.isaaclab.stair_contact_curriculum import training_contact_mode
from simulation.isaaclab.stair_course import compatible_course_source
from simulation.isaaclab.stair_signal_config import ppo_discount, reward_profile
from simulation.isaaclab.stair_slip import LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID

# The integrated course adds optional reward and contact experiments. Its default
# legacy reward, strict contact handling, and nominal 12/24 s episode are unchanged.
PRE_INTEGRATION = "7af13ccceead66c0e1a71aa41fdccdf031dacc47143127b1bbe3c750ade5fd08"
INTEGRATED = "282c92bf7d34350f404356a6bd1ae019bb7239a2bedfa432983232044a2f2b7c"


def compatible_resume_course(recorded, current, rule):
    if compatible_course_source(recorded, current, rule):
        return True
    return ((recorded, current) == (PRE_INTEGRATION, INTEGRATED)
            and rule in (LEGACY_SAFE_GAIT_RULE_ID, MATERIAL_GAIT_RULE_ID)
            and training_contact_mode() == "strict" and reward_profile() == "legacy"
            and ppo_discount() == 1.0)
