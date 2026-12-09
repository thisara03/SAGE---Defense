
    def select_actions(self, observations, deterministic=False):

        actions = {}
        selected_indices = {}

        for agent_name in self.AGENT_NAMES:

            observation = observations[agent_name]

            action_mask, valid_actions = (
                self.get_valid_actions(agent_name)
            )

            with torch.no_grad():

                action, log_prob, action_probs = (
                    self.actors[agent_name].get_action(
                        observation.unsqueeze(0),
                        action_mask.unsqueeze(0),
                        deterministic=deterministic
                    )
                )

            action_index = int(action.item())

            action_name = self.ACTION_NAMES[action_index]

            if action_name not in valid_actions:
                raise RuntimeError(
                    f"Selected action {action_name} "
                    f"was not validated for {agent_name}"
                )

            actions[agent_name] = valid_actions[action_name]

            selected_indices[agent_name] = {
                "action": action_index,
                "log_prob": log_prob.squeeze(0).detach(),
                "action_mask": action_mask.detach().clone(),
                "action_probs": action_probs.squeeze(0).detach(),
                "action_name": action_name
            }

        return actions, selected_indices
