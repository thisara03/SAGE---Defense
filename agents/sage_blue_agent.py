from CybORG.Agents.SimpleAgents.BaseAgent import BaseAgent
from CybORG.Simulator.Actions import Sleep


class SAGEBlueAgent(BaseAgent):

    def __init__(self, name, np_random=None):
        super().__init__(name, np_random)
        self.action_space = {}
        self.observation = {}

    def set_initial_values(self, action_space, observation):
        self.action_space = action_space
        self.observation = observation

    def get_action(self, observation, action_space):
        self.observation = observation
        self.action_space = action_space

        # Temporary safe baseline action.
        # MAPPO policy will replace this later.
        return Sleep()

    def train(self, results):
        pass

    def end_episode(self):
        self.observation = {}