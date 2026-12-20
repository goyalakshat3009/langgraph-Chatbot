
import streamlit as st
from langgraph_database_backend import (
    chatbot,
    retrieve_all_threads,
    generate_chat_title,
    save_chat_title,
    get_chat_title,
    ensure_chat_title
)
from langchain_core.messages import HumanMessage, AIMessage
import uuid


# ****************************************
# Utility Functions
# ****************************************

def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()

    st.session_state['thread_id'] = thread_id
    add_thread(thread_id)

    st.session_state['message_history'] = []

    st.rerun()


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={
            'configurable': {
                'thread_id': str(thread_id)
            }
        }
    )

    return state.values.get('messages', [])


# ****************************************
# Session Setup
# ****************************************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = retrieve_all_threads()

add_thread(st.session_state['thread_id'])


# ****************************************
# Sidebar UI
# ****************************************

st.sidebar.title('LangGraph Chatbot')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('My Conversations')

# Get all saved threads
all_threads = retrieve_all_threads()

# Include current thread if it already has a checkpoint
if st.session_state['thread_id'] in all_threads:
    add_thread(st.session_state['thread_id'])

# Display latest conversations first
for thread_id in reversed(all_threads):

    # Get existing title or generate one for an old conversation
    title = ensure_chat_title(thread_id)

    if st.sidebar.button(title, key=f"chat_{thread_id}"):

        st.session_state['thread_id'] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:

            if isinstance(msg, HumanMessage):
                role = 'user'

            elif isinstance(msg, AIMessage):
                role = 'assistant'

            else:
                continue

            temp_messages.append({
                'role': role,
                'content': msg.content
            })

        st.session_state['message_history'] = temp_messages

        st.rerun()


# ****************************************
# Main UI
# ****************************************

# Display conversation history
for message in st.session_state['message_history']:

    with st.chat_message(message['role']):
        st.write(message['content'])


# User input
user_input = st.chat_input('Type here')


if user_input:

    thread_id = st.session_state['thread_id']

    # ****************************************
    # Generate Chat Title (only first message)
    # ****************************************

    existing_title = get_chat_title(thread_id)

    if existing_title is None:

        title = generate_chat_title(user_input)

        save_chat_title(thread_id, title)

    # ****************************************
    # Add User Message
    # ****************************************

    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })

    with st.chat_message('user'):
        st.write(user_input)


    # ****************************************
    # LangGraph Configuration
    # ****************************************

    CONFIG = {
        "configurable": {
            "thread_id": thread_id
        },
        "metadata": {
            "thread_id": thread_id
        },
        "run_name": "chat_turn"
    }


    # ****************************************
    # Generate Streaming Response
    # ****************************************

    with st.chat_message('assistant'):

        ai_message = st.write_stream(

            message_chunk.content

            for message_chunk, metadata in chatbot.stream(

                {
                    'messages': [
                        HumanMessage(content=user_input)
                    ]
                },

                config=CONFIG,

                stream_mode='messages'
            )

            if isinstance(message_chunk, AIMessage)
            and isinstance(message_chunk.content, str)
            and message_chunk.content
        )

    # Save assistant response in session history
    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message
    })

    # Refresh sidebar to show the generated title
    st.rerun()
