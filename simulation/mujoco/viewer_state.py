# Author: Codex (IIC)
"""Copy accepted physics state into independent MuJoCo objects for the GUI."""
import copy

import mujoco
import numpy as np


class ViewerState:
    def __init__(self, model, data):
        self._source_model = model
        self.model = copy.copy(model)
        self.data = mujoco.MjData(self.model)
        self._fields = mujoco.mjtState.mjSTATE_INTEGRATION
        self._state = np.empty(mujoco.mj_stateSize(model, self._fields))
        self.update(data)

    def update(self, accepted_data):
        """Populate the viewer copy; callers hold the viewer lock while it is open."""
        mujoco.mj_getState(self._source_model, accepted_data, self._state, self._fields)
        mujoco.mj_setState(self.model, self.data, self._state, self._fields)
        mujoco.mj_forward(self.model, self.data)
