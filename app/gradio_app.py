import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load model + tokenizer
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained("path/to/your/fine-tuned-model", device_map="auto")

def chat_interface(message):
    system_prompt = "You are a helpful assistant that answers questions about ITER College."
    prompt = (
        f"<s>[SYSTEM] {system_prompt} [/SYSTEM]\n"
        f"[USER] {message} [/USER]\n"
        f"[ASSISTANT]"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "[ASSISTANT]" in full_text:
        answer = full_text.split("[ASSISTANT]", 1)[1].split("[/ASSISTANT]")[0].strip()
    else:
        answer = full_text.strip()

    return answer

with gr.Blocks() as demo:
    gr.Markdown(
        """
        # 🎓 ITER College Q&A Assistant  
        _Powered by a fine-tuned open-source LLM with LoRA._

        **_Built by Utkarsh Ayush (CSE B.Tech, ITER)._**
        """
    )

    chatbot = gr.Chatbot()
    msg = gr.Textbox()
    clear = gr.Button("Clear")

    def respond(message, chat_history):
        answer = chat_interface(message)
        chat_history = chat_history + [(message, answer)]
        return "", chat_history

    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: ([], ""), None, [chatbot, msg])

demo.launch()
