"""
Gradio UI
AI Sales Intelligence Assistant
"""

import uuid
import gradio as gr

from agent import build_agent, chat

agent = None

session_id = str(uuid.uuid4())


# ==========================================================
# INITIALIZE AGENT
# ==========================================================

def initialize(api_key):

    global agent

    if not api_key:

        return (
            "Please enter OpenAI API Key",
            gr.update(interactive=False)
        )

    agent = build_agent(api_key)

    return (
        "Agent Initialized Successfully",
        gr.update(interactive=True)
    )


# ==========================================================
# CHAT FUNCTION
# ==========================================================

def respond(message, history, thread_id):

    global agent

    if agent is None:
        history.append({
            "role": "assistant",
            "content": "Please initialize agent first."
        })
        return history, ""

    # add user message (correct format)
    history.append({
        "role": "user",
        "content": message
    })

    # get agent response
    answer = chat(agent, message, thread_id)

    # add assistant message (correct format)
    history.append({
        "role": "assistant",
        "content": answer
    })

    return history, ""


# ==========================================================
# NEW SESSION
# ==========================================================

def new_session():

    sid = str(uuid.uuid4())

    return [], sid, sid[:8]


# ==========================================================
# EXAMPLES
# ==========================================================

EXAMPLES = [

    "Show total sales",

    "Who are the top customers?",

    "Which products generated highest revenue?",

    "Compare sales by region",

    "Forecast next month sales",

    "Convert USD to PKR",

    "Latest motorcycle spare parts market news"
]


# ==========================================================
# UI
# ==========================================================

with gr.Blocks() as demo:

    state = gr.State(session_id)

    gr.Markdown(
        """
# 📊 SalesGPT

### AI Sales Intelligence Assistant

LangChain + LangGraph + Memory + APIs
"""
    )

    api_key = gr.Textbox(
        label="OpenAI API Key",
        type="password"
    )

    init_btn = gr.Button(
        "Initialize Agent"
    )

    status = gr.Textbox(
        label="Status",
        interactive=False
    )

    chatbot = gr.Chatbot(
        height=500
        #type="messages"   # ✅ REQUIRED for dict format
    )

    msg = gr.Textbox(
        label="Ask Sales Questions",
        interactive=False
    )

    send = gr.Button("Send")

    new_chat = gr.Button("New Session")

    gr.Examples(
        examples=[[x] for x in EXAMPLES],
        inputs=msg
    )

    init_btn.click(
        initialize,
        api_key,
        [status, msg]
    )

    send.click(
        respond,
        [msg, chatbot, state],
        [chatbot, msg]
    )

    msg.submit(
        respond,
        [msg, chatbot, state],
        [chatbot, msg]
    )

    new_chat.click(
        new_session,
        outputs=[
            chatbot,
            state,
            status
        ]
    )

demo.launch()