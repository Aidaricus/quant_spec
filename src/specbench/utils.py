from fastchat.conversation import Conversation


def _build_prompt( user_input: str, conv_template: Conversation) -> str:
        conv_template.append_message(conv_template.roles[0], user_input)
        conv_template.append_message(conv_template.roles[1], None)
        conv_template.stop_str = "</s>"
        return conv_template.get_prompt()