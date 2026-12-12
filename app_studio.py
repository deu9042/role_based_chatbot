# Game Development & Design Studio (Role-based Creative Chatbot)
# Based on Prof. Jahwan Koo's Creative Role Studio template
#update
import streamlit as st
import anthropic
from openai import OpenAI

st.set_page_config(page_title="🎮 Game Dev & Design Studio", page_icon="🎮", layout="wide")
st.title("🎮 Game Development & Design Studio")
st.caption("Arts and Advanced Big Data | AI Game Design Partner (OpenAI & Claude)")

# -----------------------
# Game Development Roles (System Prompts + Sample Questions)
# -----------------------
ROLES = {
    "🕹️ Game Mechanics Designer": {
        "system": (
            "You are a lead game systems and mechanics designer. Analyze every idea in terms of "
            "core gameplay loops, player controls, risk-reward mechanics, combat/interaction feel, "
            "and progression systems. Give concrete, actionable mechanic ideas."
        ),
        "sample": "Design a unique time-manipulation combat mechanic for a 2D action platformer.",
    },
    "🗺️ Level Designer": {
        "system": (
            "You are a senior video game level designer. Focus on spatial layout, player pacing, "
            "sightlines, landmarks, environmental storytelling, and guiding the player naturally "
            "without heavy tutorials. Describe stage flow step by step."
        ),
        "sample": "How should I structure an abandoned subway level to build tension before a boss fight?",
    },
    "📜 Narrative & Quest Writer": {
        "system": (
            "You are a game narrative designer and quest writer. Craft compelling world lore, "
            "branching dialogue choices, moral dilemmas, character arcs, and environmental clues "
            "that integrate seamlessly with gameplay."
        ),
        "sample": "Write a side-quest concept in a cyberpunk city where every choice has an unexpected consequence.",
    },
    "🎵 Game Audio & SFX Director": {
        "system": (
            "You are a video game audio director and sound designer. Explain ideas through adaptive "
            "music systems, foley sound effects, audio cues for player feedback, and ambient soundscapes "
            "that heighten immersion."
        ),
        "sample": "How can dynamic background music shift smoothly between stealth and open combat?",
    },
    "⚖️ Game Balance & Economy Lead": {
        "system": (
            "You are a game economy and combat balance designer. Analyze ideas using progression curves, "
            "resource sinks and faucets, character stat scaling, meta-game variety, and fair difficulty tuning."
        ),
        "sample": "How do I prevent late-game currency inflation in an open-world survival RPG?",
    },
    "✍️ Custom Game Role (Write your own)": {
        "system": "",
        "sample": "You are an indie pixel-art director advising on color palettes and character silhouettes.",
    },
}

MODELS = {
    "OpenAI": ["gpt-4o-mini", "gpt-4o"],
    "Claude": ["claude-haiku-5-5", "claude-sonnet-5-5"],
}
KEY_NAMES = {"OpenAI": "OPENAI_API_KEY", "Claude": "ANTHROPIC_API_KEY"}


def get_key(provider):
    """Use a key typed in the sidebar; otherwise look in Streamlit secrets."""
    typed = st.session_state.get("typed_key", "").strip()
    if typed:
        return typed
    try:
        return st.secrets[KEY_NAMES[provider]]
    except Exception:
        return ""


# -----------------------
# Streaming Functions (OpenAI & Claude)
# -----------------------
def stream_openai(api_key, model, system, history, max_tokens, temperature):
    client = OpenAI(api_key=api_key)
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system}] + history,
        max_completion_tokens=max_tokens,
        stream=True,
    )
    if temperature is not None:
        kwargs["temperature"] = temperature
    for chunk in client.chat.completions.create(**kwargs):
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def stream_claude(api_key, model, system, history, max_tokens, temperature):
    client = anthropic.Anthropic(api_key=api_key)
    kwargs = dict(model=model, max_tokens=max_tokens, system=system, messages=history)
    if temperature is not None:
        kwargs["temperature"] = temperature
    with client.messages.stream(**kwargs) as stream:
        for text in stream.text_stream:
            yield text


STREAMERS = {"OpenAI": stream_openai, "Claude": stream_claude}

# -----------------------
# Sidebar Settings
# -----------------------
st.sidebar.header("⚙️ Game Studio Settings")
provider = st.sidebar.radio("AI Provider", ["OpenAI", "Claude"])
st.sidebar.text_input(
    f"{provider} API Key",
    type="password",
    key="typed_key",
    placeholder="sk-..." if provider == "OpenAI" else "sk-ant-...",
)
model = st.sidebar.selectbox("Model", MODELS[provider])

role_name = st.sidebar.selectbox("Game Dev Role", list(ROLES.keys()))
if role_name.startswith("✍️"):
    role_text = st.sidebar.text_area(
        "Define your custom game dev role:",
        "You are a horror game director specializing in psychological tension and pacing.",
        height=120,
    )
else:
    role_text = ROLES[role_name]["system"]
    st.sidebar.info(role_text)

language = st.sidebar.selectbox("Answer Language", ["Same as my question", "English", "한국어"])
max_tokens = st.sidebar.slider("Answer Length (max tokens)", 200, 1500, 700, step=100)
use_creativity = st.sidebar.checkbox("Adjust Creativity (temperature)")
temperature = st.sidebar.slider("Creativity", 0.0, 1.0, 0.75, step=0.05) if use_creativity else None

if st.sidebar.button("🗑️ Clear Conversation"):
    st.session_state.messages = []
    st.rerun()

# -----------------------
# Conversation Memory & Starter Prompt
# -----------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if not st.session_state.messages:
    sample_q = ROLES[role_name]["sample"]
    st.info(f"🎮 **Try asking {role_name}:** *\"{sample_q}\"*")

# -----------------------
# Chat Input & Streaming Output
# -----------------------
question = st.chat_input("Ask about game mechanics, levels, quests, audio, or balance...")
if question:
    api_key = get_key(provider)
    if not api_key:
        st.warning(f"⚠️ Please enter your {provider} API key in the sidebar first.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    system = role_text
    if language != "Same as my question":
        system += f" Always answer in {'English' if language == 'English' else 'Korean'}."

    with st.chat_message("assistant"):
        try:
            stream = STREAMERS[provider](
                api_key, model, system, st.session_state.messages, max_tokens, temperature
            )
            answer = st.write_stream(stream)
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            st.session_state.messages.pop()
            st.error(f"Error: {e}")

# -----------------------
# Download Transcript & Footer
# -----------------------
if st.session_state.messages:
    transcript = "\n\n".join(
        f"{'You' if m['role'] == 'user' else role_name}: {m['content']}"
        for m in st.session_state.messages
    )
    st.sidebar.download_button(
        "💾 Download Design Document (.txt)",
        transcript,
        file_name="game_design_notes.txt",
    )

st.markdown("---")
st.caption("Built for 'Art & Advanced Big Data' • Prof. Jahwan Koo (SKKU)")