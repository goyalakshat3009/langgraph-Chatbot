
import streamlit as st
from langgraph_tool_backend import chatbot
from langchain_core.messages import HumanMessage, AIMessage
import uuid


# ******************** Utility Functions ********************

def generate_thread_id():
    return str(uuid.uuid4())


def reset_chat():
    thread_id = generate_thread_id()

    st.session_state['thread_id'] = thread_id

    add_thread(thread_id)

    st.session_state['message_history'] = []


def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)


def load_conversation(thread_id):

    state = chatbot.get_state(
        config={'configurable': {'thread_id': thread_id}}
    )

    return state.values.get('messages', [])


# ******************** Session Setup ********************

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()

if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = []

# Add current thread ID to the list
add_thread(st.session_state['thread_id'])


# ******************** Sidebar UI ********************

st.sidebar.title('LangGraph Chatbot')

# New Chat Button
if st.sidebar.button('New Chat'):

    reset_chat()

    st.rerun()


st.sidebar.header('My Conversations')

# Display all thread IDs as clickable buttons
for thread_id in st.session_state['chat_threads'][::-1]:

    if st.sidebar.button(str(thread_id), key=thread_id):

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


# ******************** Main UI ********************

# Display conversation history
for message in st.session_state['message_history']:

    with st.chat_message(message['role']):
        st.write(message['content'])


# User input
user_input = st.chat_input('Type here')


if user_input:

    # Add user message to history
    st.session_state['message_history'].append({
        'role': 'user',
        'content': user_input
    })

    with st.chat_message('user'):
        st.write(user_input)

    CONFIG = {
        'configurable': {
            'thread_id': st.session_state['thread_id']
        }
    }

    # Stream assistant response
    with st.chat_message('assistant'):

        def ai_only_stream():

            for message_chunk, metadata in chatbot.stream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages'
            ):

                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

    # Save assistant response in session history
    st.session_state['message_history'].append({
        'role': 'assistant',
        'content': ai_message
    })
