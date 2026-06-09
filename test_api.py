import requests

# Modelo que vamos testar
HF_MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL_ID}"

# Seu token Hugging Face
HF_API_TOKEN = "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"

headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
payload = {"inputs": "Olá, este é um teste local."}

def main():
    print("🔗 Testando conexão com Hugging Face API...")
    print("Modelo:", HF_MODEL_ID)
    print("URL:", API_URL)

    try:
        response = requests.post(API_URL, headers=headers, json=payload)
        print("\n✅ Status:", response.status_code)
        print("📩 Resposta JSON:", response.json())
    except Exception as e:
        print("\n❌ Erro ao conectar:", e)

if __name__ == "__main__":
    main()
