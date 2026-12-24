"""Local chat served at /chat."""
from shifter_serve.ui import page


def chat_html():
    return page('chat')
