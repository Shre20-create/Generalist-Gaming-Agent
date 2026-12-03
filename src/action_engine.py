class ActionEngine:

    def __init__(self, available_actions):

        self.available_actions = available_actions

    def select_action(self, action_id):

        if not isinstance(action_id, int):
            raise TypeError("Action ID must be an integer")

        if action_id < 0 or action_id >= len(
            self.available_actions
        ):
            raise ValueError("Invalid action ID")

        return self.available_actions[action_id]
