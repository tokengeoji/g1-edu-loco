"""Fixed launch contracts for the Round 2 intervention and its single-factor ankle comparison."""
ROUND2 = "isaac-g1-official-stair-material-round2-v5"
ANKLE = "isaac-g1-official-stair-material-round2-ankle-ab"
PARENT_SHA256 = "f552d92d07ee300bd1702bb73901ee6442a5754617c164aee98a5d9db538d261"
ENVIRONMENT = {
    "G1_STAIR_HEADING_PROFILE": "straight-stair-heading-v2",
    "G1_STAIR_CRITIC_CONTEXT": "heading-v1",
    "G1_STAIR_STRAIGHT_EXPOSURE": "balanced-half-v1",
    "G1_STAIR_DOMAIN_PROFILE": "entry-pose-v1",
    "G1_STAIR_SYMMETRY_PROFILE": "mirror-v1",
}


def training_environment(run):
    if run not in (ROUND2, ANKLE):
        return {}
    env = dict(ENVIRONMENT)
    if run == ANKLE:
        env["G1_STAIR_REWARD_PROFILE"] = "all-support-ankle-v1"
    return env


def training_factors(env):
    factors = {key: env[value] for key, value in (
        ("critic_context", "G1_STAIR_CRITIC_CONTEXT"),
        ("heading_profile", "G1_STAIR_HEADING_PROFILE"),
        ("straight_exposure", "G1_STAIR_STRAIGHT_EXPOSURE"),
    )}
    if "G1_STAIR_REWARD_PROFILE" in env:
        factors["reward_profile"] = env["G1_STAIR_REWARD_PROFILE"]
    return factors
