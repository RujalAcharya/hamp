import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "mps" if torch.backends.mps.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)

if __name__ == "__main__":
    inputs = tokenizer("The future of AI is", return_tensors="pt").to(device)  # ty: ignore[not-callable]
    outputs = model.generate(**inputs, max_new_tokens=50, do_sample=True)

    print(tokenizer.decode(outputs[0], skip_special_tokens=True))  # ty: ignore[missing-union-attribute]