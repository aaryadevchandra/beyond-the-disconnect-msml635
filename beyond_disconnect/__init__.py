"""Beyond the Disconnect: shared C172P/JSBSim simulator core, Gymnasium env, controllers and metrics."""
import gymnasium as gym

from .env import OBS_NAMES, OBS_VERSION, C172AttitudeEnv, run_episode  # noqa: F401

ENV_ID = 'BeyondDisconnect/C172Attitude-v1'
if ENV_ID not in gym.registry:
    gym.register(id=ENV_ID, entry_point='beyond_disconnect.env:C172AttitudeEnv')
