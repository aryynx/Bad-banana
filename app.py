from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

app = FastAPI(title="Unhinged AI Service")

# Configure global model state
MODEL_ID = "Qwen/Qwen3.5-2B-Base"
adapter_path = "./vision-adapter-v1"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("Loading unhinged model backend...")
tokenizer = AutoTokenizer.from_pretrained(adapter_path)
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)
model = PeftModel.from_pretrained(base_model, adapter_path)

class GenerationRequest(BaseModel):
    prompt: str
    max_tokens: int = 120
    temperature: float = 0.85

@app.post("/generate")
def generate_response(request: GenerationRequest):
    try:
        formatted_input = f"<|im_start|>user\n{request.prompt}\n<|im_end|>\n<|im_start|>assistant\n"
        inputs = tokenizer(formatted_input, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].shape[1]
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                do_sample=True,
                temperature=request.temperature,
                top_p=0.92
            )
        
        generated_tokens = outputs[0][input_len:]
        response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
