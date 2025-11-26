import os
import argparse
from pypdf import PdfReader
import ollama

def extract_text_from_pdf(pdf_path):
    """
    Reads the PDF and returns the raw text content.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"The file {pdf_path} was not found.")

    print(f"Reading PDF: {pdf_path}...")
    reader = PdfReader(pdf_path)
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"
    return full_text

def smart_chunk_text(text, max_chunk_size=1200):
    """
    Splits text into chunks of paragraphs.
    Smaller chunks (1200 chars) prevent the model from getting lazy and summarizing.
    """
    paragraphs = text.split('\n\n')
    chunks = []
    current_chunk = ""

    for para in paragraphs:
        clean_para = para.strip()
        if not clean_para:
            continue
            
        if len(current_chunk) + len(clean_para) < max_chunk_size:
            current_chunk += clean_para + "\n\n"
        else:
            chunks.append(current_chunk)
            current_chunk = clean_para + "\n\n"
    
    if current_chunk:
        chunks.append(current_chunk)
    
    return chunks

def process_chunk_with_ollama(current_chunk, previous_context, model_name):
    """
    Sends text to Ollama with Few-Shot examples to guide smaller models.
    """
    
    # We use your specific PDF style as the "Gold Standard" example.
    prompt = f"""
    You are a robotic script formatter. You do not write stories. You only reformat text.
    
    TASK:
    Convert the TEXT TO CONVERT into a Full Cast Audio Script.
    
    RULES:
    1.  **VERBATIM ONLY:** Do not add words. Do not remove words. Do not summarize.
    2.  **DIALOGUE:** Character Name : "Dialogue" {{emotion : "emotion_name"}}
        * The emotion tag MUST be on the same line as the dialogue.
    3.  **NARRATION:** Narrator : Text
    4.  **SOUNDS:** If a sound or atmosphere is described, add it on a NEW LINE using this format:
        {{Surrounding Sound : "Description of sound"}}
    5.  **SPLIT:** If narration interrupts dialogue, split it into separate lines.

    ### EXAMPLES (Follow this pattern exactly):

    Input Text:
    "That's not from the market," she said. The words were practical. "And it's certainly not from the Morrow Guild."
    
    Output Script:
    Maren : "That's not from the market," {{emotion : "practical"}}
    Narrator : she said. The words were practical.
    Maren : "And it's certainly not from the Morrow Guild."

    Input Text:
    It hummed not with electricity, but with an insistence. "It hums," interjected Lira, who had refused to wear gloves.
    
    Output Script:
    Narrator : It hummed not with electricity, but with an insistence.
    {{Surrounding Sound : "Low electrical humming"}}
    Lira : "It hums," {{emotion : "sharp"}}
    Narrator : interjected Lira, who had refused to wear gloves.

    Input Text:
    The train rattled past, shaking the windows. "I can't hear you!" he shouted.
    
    Output Script:
    {{Surrounding Sound : "Train rattling and windows shaking"}}
    Narrator : The train rattled past, shaking the windows.
    Character : "I can't hear you!" {{emotion : "shouting"}}
    
    ### END EXAMPLES

    CONTEXT (What happened before):
    {previous_context[-300:] if previous_context else "Start of story."}

    TEXT TO CONVERT:
    {current_chunk}

    OUTPUT (Script format only):
    """

    # Temperature 0.1 makes the model highly deterministic and less likely to hallucinate/summarize.
    response = ollama.chat(
        model=model_name, 
        messages=[{'role': 'user', 'content': prompt}],
        options={'temperature': 0.1} 
    )

    return response['message']['content']

def main():
    parser = argparse.ArgumentParser(description="Optimized PDF to Script Converter")
    parser.add_argument("input_pdf", help="Path to input PDF")
    parser.add_argument("--model", default="qwen3:32b", help="Ollama model name")
    parser.add_argument("--output", default="final_script.txt", help="Output filename")
    
    args = parser.parse_args()

    try:
        raw_text = extract_text_from_pdf(args.input_pdf)
        chunks = smart_chunk_text(raw_text)
        
        full_script = ""
        previous_text = ""

        print(f"Detected {len(chunks)} blocks. Starting conversion using {args.model}...")

        for i, chunk in enumerate(chunks):
            print(f"Processing block {i+1}/{len(chunks)}...")
            
            script_segment = process_chunk_with_ollama(chunk, previous_text, args.model)
            
            # Post-processing clean up: ensure we didn't get extra chatter
            if "Here is the script" in script_segment:
                script_segment = script_segment.replace("Here is the script", "")
            
            full_script += script_segment + "\n\n"
            previous_text = chunk 

        with open(args.output, "w", encoding="utf-8") as f:
            f.write(full_script)
            
        print(f"Success! Saved to {args.output}")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()

# import os
# import argparse
# import re
# from pypdf import PdfReader
# import ollama

# def extract_text_from_pdf(pdf_path):
#     """
#     Reads the PDF and returns the raw text content.
#     """
#     if not os.path.exists(pdf_path):
#         raise FileNotFoundError(f"The file {pdf_path} was not found.")

#     print(f"Reading PDF: {pdf_path}...")
#     reader = PdfReader(pdf_path)
#     full_text = ""
#     for page in reader.pages:
#         text = page.extract_text()
#         if text:
#             # Clean up some common PDF extraction artifacts (like page numbers or headers if simple)
#             # but keep the core text intact.
#             full_text += text + "\n"
#     return full_text

# def smart_chunk_text(text, max_chunk_size=1500):
#     """
#     Splits text into smaller chunks (paragraphs) to ensure the LLM
#     doesn't summarize or skip content. 
#     Smaller chunks = Higher accuracy for verbatim constraints.
#     """
#     # Split by double newlines to get paragraphs
#     paragraphs = text.split('\n\n')
#     chunks = []
#     current_chunk = ""

#     for para in paragraphs:
#         # Clean up excessive whitespace within the paragraph
#         clean_para = para.strip()
#         if not clean_para:
#             continue
            
#         if len(current_chunk) + len(clean_para) < max_chunk_size:
#             current_chunk += clean_para + "\n\n"
#         else:
#             chunks.append(current_chunk)
#             current_chunk = clean_para + "\n\n"
    
#     if current_chunk:
#         chunks.append(current_chunk)
    
#     return chunks

# def process_chunk_with_ollama(current_chunk, previous_context, model_name):
#     """
#     Sends text to Ollama with strict instructions to format as a script
#     without changing the source text.
#     """
    
#     prompt = f"""
#     You are a professional Audiobook Script Formatter. 
#     Your goal is to convert a novel into a script format for voice actors.
    
#     INPUT CONTEXT (What happened just before):
#     {previous_context[-500:] if previous_context else "Start of story."}

#     TEXT TO CONVERT:
#     {current_chunk}

#     STRICT CONSTRAINTS:
#     1. DO NOT change, summarize, or delete any text. Include EVERY word from the "TEXT TO CONVERT".
#     2. Format dialogue as: Character Name : "Dialogue" (Emotion)
#     3. Format narration as: Narrator : Text
#     4. Detect sound effects or atmosphere described in the text and add them as tags in brackets, e.g., (Sound of wind howling), (breathy sigh).
#     5. Place sound tags exactly where they happen in the sentence.
#     6. If a line is split between dialogue and narration, break it up.
#        Example Input: "Hello," she said softly, opening the door.
#        Example Output: 
#        Character : "Hello," (softly)
#        Narrator : she said softly, opening the door. (Sound of door creaking)

#     OUTPUT FORMAT:
#     Just the script lines. No intro text.
#     """

#     response = ollama.chat(model=model_name, messages=[
#         {
#             'role': 'user',
#             'content': prompt,
#         },
#     ])

#     return response['message']['content']

# def main():
#     parser = argparse.ArgumentParser(description="Convert PDF to Full-Cast Audiobook Script")
#     parser.add_argument("input_pdf", help="Path to input PDF")
#     parser.add_argument("--model", default="llama3", help="Ollama model name (e.g. llama3, mistral)")
#     parser.add_argument("--output", default="full_cast_script.txt", help="Output filename")
    
#     args = parser.parse_args()

#     try:
#         # 1. Extract
#         raw_text = extract_text_from_pdf(args.input_pdf)
        
#         # 2. Chunk (Smaller chunks for higher fidelity)
#         chunks = smart_chunk_text(raw_text, max_chunk_size=1000)
        
#         full_script = ""
#         previous_text = ""

#         print(f"Detected {len(chunks)} text blocks. Processing...")

#         # 3. Process
#         for i, chunk in enumerate(chunks):
#             print(f"Converting block {i+1}/{len(chunks)}...")
            
#             script_segment = process_chunk_with_ollama(chunk, previous_text, args.model)
            
#             full_script += script_segment + "\n\n"
#             previous_text = chunk # Update context for next loop

#         # 4. Save
#         with open(args.output, "w", encoding="utf-8") as f:
#             f.write(full_script)
            
#         print(f"Done! Script saved to {args.output}")

#     except Exception as e:
#         print(f"Error: {e}")

# if __name__ == "__main__":
#     main()



