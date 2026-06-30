"""
=============================================================================
    LLM Concepts Educational App - For High School Students
=============================================================================

    This Streamlit app demonstrates 3 core concepts of Large Language Models:
    
    1. Zero-shot vs Few-shot Prompting - How examples improve AI accuracy
    2. Chain of Thought (CoT) - How step-by-step thinking helps AI solve problems
    3. Structured Data Extraction - How to turn messy text into organized JSON
    
    The app supports multiple AI models:
    - gemma4:12b-mlx: Fast, runs locally on your Mac
    - gemma4:31b-cloud: More powerful cloud-based model
    
    To run this app:
        1. Make sure Ollama is running: open Terminal and type 'ollama serve'
        2. Open another terminal and run: streamlit run app.py
        3. Your browser will open automatically with the app!
        4. Choose your model from the sidebar dropdown!

    Author: Educational Demo for Session 10
=============================================================================
"""

# =============================================================================
# IMPORTS - We need these Python libraries for our app
# =============================================================================

import streamlit as st  # The web framework - creates buttons, text boxes, etc.
import ollama           # Python client to talk to our local AI (Ollama)
import instructor       # Helps us get structured JSON output from the AI
from pydantic import BaseModel  # Defines the "shape" of data we expect
from typing import List  # For making lists in our data model
import json             # For pretty-printing JSON data

# =============================================================================
# APP CONFIGURATION - Set up the page title and layout
# =============================================================================

# The page config must be the first Streamlit command we run
st.set_page_config(
    page_title="LLM Concepts for Students",  # Title shown in browser tab
    page_icon=" ",                          # Fun emoji in the browser tab
    layout="wide"                           # Use full screen width
)

# =============================================================================
# CONSTANTS - Available models for the app
# =============================================================================

# List of available models that students can choose from
# Each model has different characteristics (size, speed, capability)
AVAILABLE_MODELS = {
    "gemma4:12b-mlx": {
        "name": "Gemma 4 12B (Local)",
        "description": "Fast, runs locally on your Mac. Great for quick demos!",
        "type": "local"
    },
    "gemma4:31b-cloud": {
        "name": "Gemma 4 31B (Cloud)",
        "description": "More powerful cloud model. Slower but more capable.",
        "type": "cloud"
    }
}

# =============================================================================
# HELPER FUNCTION: Call the AI Model
# =============================================================================

def call_ollama(prompt: str, system_message: str = None) -> str:
    """
    Send a prompt to the AI model and get a response back.
    
    Think of this function like sending a text message to the AI:
    - prompt: What you want to ask the AI
    - system_message: Optional instructions that tell the AI how to behave
    
    Args:
        prompt: The main question or instruction for the AI
        system_message: Optional instructions (like "You are a helpful assistant")
        
    Returns:
        The AI's response as a string, or an error message if something went wrong
    """
    
    # Build the list of messages to send to the AI
    # Messages are like a conversation history - the AI reads them in order
    messages = []
    
    # If we have a system message, add it first
    # System messages set the AI's "personality" or role
    if system_message:
        messages.append({"role": "system", "content": system_message})
    
    # Add the user's prompt as the main message
    messages.append({"role": "user", "content": prompt})
    
    try:
        # Get the selected model from session_state
        # This allows users to switch models on the fly
        model = st.session_state.get("selected_model", "gemma4:12b-mlx")
        
        # Send the messages to Ollama and get a response
        # The chat function sends a conversation to the AI model
        response = ollama.chat(
            model=model,  # Which AI model to use (user-selected)
            messages=messages  # The conversation to send
        )
        
        # Extract just the text content from the AI's response
        # The response object contains more than just text, but we only need the content
        return response["message"]["content"]
        
    except Exception as e:
        # If anything goes wrong (Ollama not running, model not found, etc.)
        # Return a friendly error message instead of crashing
        return f"  Error: {str(e)}\n\nMake sure Ollama is running! Open Terminal and type: ollama serve"


# =============================================================================
# SIDEBAR - Model Selection & Navigation
# =============================================================================

# The sidebar is the menu on the left side of the screen
st.sidebar.title("  LLM Concepts App")

# --- MODEL SELECTION ---
# Let students choose which AI model to use for the demonstrations
st.sidebar.write("**  Choose a Model:**")
st.sidebar.write("Different models have different strengths:")

# Create a dropdown to select the model
# The model_name is stored in session_state so it persists across interactions
if "selected_model" not in st.session_state:
    st.session_state.selected_model = "gemma4:12b-mlx"

# Model selection dropdown
selected_model_key = st.sidebar.selectbox(
    "Select AI Model:",
    options=list(AVAILABLE_MODELS.keys()),
    format_func=lambda x: AVAILABLE_MODELS[x]["name"],
    index=0,  # Default to first option (gemma4:12b-mlx)
    help="Choose which AI model to use for demonstrations"
)

# Store the selected model in session_state
st.session_state.selected_model = selected_model_key

# Show info about the selected model
model_info = AVAILABLE_MODELS[selected_model_key]
if model_info["type"] == "local":
    st.sidebar.success(f"  {model_info['name']}")
    st.sidebar.caption(f" {model_info['description']}")
else:
    st.sidebar.info(f"☁️ {model_info['name']}")
    st.sidebar.caption(f" {model_info['description']}")

st.sidebar.markdown("---")

# --- TAB NAVIGATION ---
st.sidebar.write("**  Choose a Topic:**")

# Create 3 tabs - one for each concept we're teaching
# Tabs are like chapters in a textbook - each one covers a different topic
tab1, tab2, tab3 = st.tabs([
    "  Prompting (Zero/Few-shot)",   # Tab 1: How examples help AI
    "  Chain of Thought",             # Tab 2: Step-by-step thinking
    "  Structured Data Extraction"    # Tab 3: Messy text to clean JSON
])


# =============================================================================
# TAB 1: ZERO-SHOT vs FEW-SHOT PROMPTING
# =============================================================================
# 
# CONCEPT: The AI is like a student taking a test.
# - Zero-shot = giving the test question with NO examples
# - Few-shot = giving a few practice examples first, THEN the real question
#
# Just like how practicing with examples helps YOU learn, giving the AI
# examples helps it understand what you want!
#
# =============================================================================

with tab1:
    # Tab title and explanation
    st.header("  Prompting Techniques: Zero-shot vs Few-shot")
    st.write("""
    **What's the difference?**
    
    | Technique | What it means | When to use it |
    |-----------|---------------|----------------|
    | **Zero-shot** | Ask the AI directly with NO examples | Simple, clear tasks |
    | **Few-shot** | Give the AI a few examples FIRST, then ask | Complex or ambiguous tasks |
    
    Try both below and see how the AI's answers change!
    """)
    
    # Create a text area for the user to type a movie review
    # The 'value' parameter sets the default text (so students can just click Run!)
    movie_review = st.text_area(
        "Write a movie review (or use the example below):",
        value="This movie was absolutely terrible! The acting was wooden, the plot made no sense, and I nearly fell asleep halfway through. Save your money and skip this one.",
        height=120  # Make the text box taller so students can see more text
    )
    
    # Create two columns for the buttons (side by side layout)
    col1, col2 = st.columns(2)
    
    # --- ZERO-SHOT PROMPTING ---
    with col1:
        # When the user clicks this button, run zero-shot prompting
        if st.button("  Run Zero-Shot", key="zero_shot"):
            
            # ZERO-SHOT: Just ask the question directly, no examples
            # This is like taking a test cold - no practice problems!
            zero_shot_prompt = f"""Classify the sentiment of the following movie review as one of: Positive, Negative, or Neutral.

Review: {movie_review}

Sentiment:"""
            
            st.write("**📤 What we sent to the AI (the prompt):**")
            # Show the prompt in a code block so students can see exactly what's sent
            st.code(zero_shot_prompt, language=None)
            
            # Actually call the AI with this prompt
            with st.spinner("  AI is thinking..."):
                result = call_ollama(zero_shot_prompt)
            
            # Show the AI's response
            st.write("**📥 The AI's response:**")
            st.info(result)
    
    # --- FEW-SHOT PROMPTING ---
    with col2:
        # When the user clicks this button, run few-shot prompting
        if st.button("  Run Few-Shot", key="few_shot"):
            
            # FEW-SHOT: Give examples FIRST, then ask the question
            # This is like practicing before the real test!
            few_shot_prompt = f"""Classify the sentiment of movie reviews as Positive, Negative, or Neutral.

Here are some examples:

Review: "I loved every minute of this film! The characters were deep and the story was beautiful."
Sentiment: Positive

Review: "It was okay. Nothing special but not terrible either. I'd watch it again if it was on TV."
Sentiment: Neutral

Review: "Worst movie ever made. The dialogue was cringe-worthy and the special effects looked like they were from the 90s."
Sentiment: Negative

Now classify this review:

Review: {movie_review}

Sentiment:"""
            
            st.write("**📤 What we sent to the AI (the prompt with examples):**")
            # Show the prompt so students can see the difference
            st.code(few_shot_prompt, language=None)
            
            # Call the AI with the few-shot prompt
            with st.spinner("  AI is thinking..."):
                result = call_ollama(few_shot_prompt)
            
            # Show the result
            st.write("**📥 The AI's response:**")
            st.info(result)
    
    # --- EXPLANATION BOX ---
    st.success("""
     **Why does Few-shot work better?**
    
    When you give the AI examples, you're teaching it the pattern you want:
    - "Here's what a Positive review looks like..."
    - "Here's what a Negative review looks like..."
    - "Now apply that pattern to THIS review..."
    
    It's like showing someone a few solved math problems before asking them to solve a new one!
    """)


# =============================================================================
# TAB 2: CHAIN OF THOUGHT (CoT) PROMPTING
# =============================================================================
#
# CONCEPT: Sometimes the AI needs to "show its work" to get the right answer.
#
# Think about math class:
# - If you just guess an answer, you might get it wrong
# - If you write out each step, you're more likely to get it right!
#
# Chain of Thought (CoT) is like telling the AI: "Don't just guess - 
# think through this step by step, like showing your work in math class."
#
# =============================================================================

with tab2:
    st.header("  Chain of Thought: Showing Your Work")
    st.write("""
    **What is Chain of Thought?**
    
    Chain of Thought (CoT) is a technique where we ask the AI to **think step by step**
    before giving a final answer. This is especially helpful for:
    
    - Math problems
    - Logic puzzles
    - Multi-step reasoning
    
    It's like the difference between guessing on a test vs. showing your work!
    """)
    
    # The trick question - this is a classic brain teaser!
    # Many AIs get this wrong because they try to answer too quickly
    trick_question = st.text_input(
        "  Enter a tricky question (or use this classic one):",
        value="If John has 5 apples, eats 2, and buys 5 times what he currently has, how many does he have?"
    )
    
    # Create two columns for side-by-side comparison
    col1, col2 = st.columns(2)
    
    # --- STANDARD PROMPT (No Chain of Thought) ---
    with col1:
        st.subheader("  Standard Prompt")
        st.write("The AI answers immediately without showing work:")
        
        # When user clicks the button
        if st.button("  Run Standard Prompt", key="standard"):
            
            # Standard prompt: Just ask the question directly
            # The AI tries to answer immediately (often gets it wrong!)
            standard_prompt = trick_question
            
            st.write("**📤 The prompt:**")
            st.code(standard_prompt, language=None)
            
            with st.spinner("  AI is thinking..."):
                result = call_ollama(standard_prompt)
            
            st.write("**📥 The AI's response:**")
            st.info(result)
    
    # --- CHAIN OF THOUGHT PROMPT ---
    with col2:
        st.subheader("  Chain of Thought Prompt")
        st.write("The AI shows its thinking process step by step:")
        
        # When user clicks the button
        if st.button("  Run Chain of Thought", key="cot"):
            
            # Chain of Thought prompt: Add "Let's think step by step"
            # This simple addition makes the AI show its reasoning!
            cot_prompt = f"""{trick_question}

Let's think step by step."""
            
            st.write("**📤 The prompt (notice the magic phrase at the end):**")
            st.code(cot_prompt, language=None)
            
            with st.spinner("  AI is thinking step by step..."):
                result = call_ollama(cot_prompt)
            
            st.write("**📥 The AI's response (notice the reasoning):**")
            st.info(result)
    
    # --- EXPLANATION BOX ---
    st.success("""
     **Why does Chain of Thought work?**
    
    When you add "Let's think step by step," you're telling the AI:
    - Don't rush to the final answer
    - Break the problem into smaller pieces
    - Show your reasoning (like showing work in math class!)
    
    **The answer to the apple problem:**
    1. John starts with 5 apples
    2. He eats 2 → 5 - 2 = 3 apples
    3. He buys 5 times what he currently has → 5 × 3 = 15 apples
    4. He now has 3 + 15 = **18 apples**
    
    The AI often gets this wrong with standard prompting because it tries
    to calculate everything at once instead of breaking it down!
    """)


# =============================================================================
# TAB 3: STRUCTURED DATA EXTRACTION
# =============================================================================
#
# CONCEPT: Turning messy human text into organized computer data (JSON).
#
# Humans write in messy, natural language. Computers need clean, structured data.
# 
# This is like a "digital form filler":
# - You give the AI a paragraph of messy text
# - You define what information you want (like a form with fields)
# - The AI reads the text and fills in the form for you!
#
# We use two powerful tools:
# - Pydantic: Defines the "shape" of our data (what fields exist, what types)
# - Instructor: Tells the AI to output data matching our Pydantic model
#
# =============================================================================

with tab3:
    st.header("  Structured Data Extraction: Messy Text → Clean JSON")
    st.write("""
    **What is Structured Data Extraction?**
    
    Imagine you have a messy paragraph about someone, and you want to organize it
    into a clean database record. That's what we're doing here!
    
    **The Process:**
    1. You write a paragraph (messy, human text)
    2. You define a "form" (Pydantic model) with specific fields
    3. The AI reads the paragraph and fills in the form automatically
    
    It's like having a robot assistant who reads emails and fills out spreadsheets for you!
    """)
    
    # --- DEFINE THE PYDANTIC MODEL ---
    # This is like designing a form or database table
    # We're telling the AI exactly what information we want to extract
    
    class UserProfile(BaseModel):
        """
        This Pydantic model defines the SHAPE of data we want to extract.
        
        Think of it like a blank form:
        - name: A text field for the person's name
        - age: A number field for their age
        - hobbies: A list (multiple items) for their hobbies
        - city: A text field for where they live
        
        The AI will read the messy text and fill in these fields for us!
        """
        name: str          # The person's full name (text)
        age: int           # Their age (whole number)
        hobbies: List[str] # A list of things they enjoy doing
        city: str          # The city they live in
    
    # Show the Pydantic model definition in the UI
    # This helps students see what "form" we're asking the AI to fill out
    st.write("**  The 'form' we want the AI to fill out (Pydantic Model):**")
    st.code("""
class UserProfile(BaseModel):
    name: str          # Text field for name
    age: int           # Number field for age
    hobbies: List[str] # List field for hobbies
    city: str          # Text field for city
    """, language="python")
    
    # --- MESSY INPUT TEXT ---
    # This is the unstructured text the AI needs to parse
    messy_bio = st.text_area(
        "  Write a messy biography (or use the example):",
        value="""My friend Alex is 18 years old. He's a really cool guy who loves 
playing basketball on weekends and reading sci-fi novels before bed. 
Oh, and he lives in New York City. He works part-time at a bookstore 
and wants to study computer science in college. His favorite color is blue.""",
        height=150
    )
    
    # --- EXTRACT DATA BUTTON ---
    if st.button("  Extract Structured Data", key="extract"):
        
        st.write("**📤 What we're sending to the AI:**")
        # Show the extraction prompt
        extraction_prompt = f"""Extract the following information from this biography:

Name:
Age:
Hobbies (as a list):
City:

Biography:
{messy_bio}"""
        
        st.code(extraction_prompt, language=None)
        
        with st.spinner("  AI is extracting and organizing the data..."):
            
            try:
                # --- USE INSTRUCTOR FOR STRUCTURED EXTRACTION ---
                # instructor patches the Ollama client to output Pydantic models
                # It's like giving the AI a form and saying "fill this out!"
                
                # Get the selected model from session_state
                model = st.session_state.get("selected_model", "gemma4:12b-mlx")
                
                # Create an instructor-patched client pointing to our Ollama
                client = instructor.from_provider(f"ollama/{model}")
                
                # The magic happens here!
                # We call the AI with our Pydantic model as the "response_model"
                # Instructor tells the AI: "Extract data that matches this shape"
                user_profile = client.create(
                    response_model=UserProfile,  # The "form" to fill out
                    messages=[
                        {
                            "role": "user",
                            "content": f"Extract structured data from this biography:\n\n{messy_bio}"
                        }
                    ]
                )
                
                # --- DISPLAY THE RESULTS ---
                st.write("**📥 The extracted, organized data:**")
                
                # Convert the Pydantic object to a dictionary for display
                extracted_data = {
                    "name": user_profile.name,
                    "age": user_profile.age,
                    "hobbies": user_profile.hobbies,
                    "city": user_profile.city
                }
                
                # Show it as pretty-printed JSON (what computers love!)
                st.json(extracted_data)
                
                # Also show it as formatted JSON in a code block
                st.write("**  Formatted JSON (what a computer would use):**")
                st.code(json.dumps(extracted_data, indent=2), language="json")
                
            except Exception as e:
                # If anything goes wrong, show a helpful error message
                st.error(f"  Extraction failed: {str(e)}")
                st.write("""
                **Troubleshooting tips:**
                - Make sure Ollama is running: `ollama serve`
                - Check that the model is available: `ollama list`
                - The AI might have trouble with very messy text - try simplifying!
                """)
    
    # --- EXPLANATION BOX ---
    st.success("""
     **Why is Structured Extraction useful?**
    
    In the real world, this technology is used for:
    - **Customer support**: Automatically extracting order numbers, names, and issues from emails
    - **Healthcare**: Pulling patient info from doctor's notes into medical records
    - **Finance**: Reading invoices and filling in accounting software
    - **Research**: Analyzing survey responses and organizing them into databases
    
    Instead of a human manually typing information into forms, the AI does it automatically!
    """)


# =============================================================================
# FOOTER - Add some helpful info at the bottom
# =============================================================================

# Get the currently selected model for display
current_model = st.session_state.get("selected_model", "gemma4:12b-mlx")
model_display = AVAILABLE_MODELS[current_model]["name"]

st.sidebar.markdown("---")
st.sidebar.write(f"""
**  Need help?**
- Make sure Ollama is running (for local models)
- Check that models are installed: `ollama list`
- Try restarting the app

**  Current Model:** {model_display}
**  Engine:** Ollama
""")
