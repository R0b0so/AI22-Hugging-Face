from config import HF_API_KEY
import requests

def classify_text(text):
    API_URL= "https://router.huggingface.co/hf-inference/models/distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    headers={"Authorization":f"Bearer {HF_API_KEY}"}
    payload={"inputs":text}

    response = requests.post(API_URL, headers=headers, json=payload)
    return response.json()

if __name__=="__main__":
    sample_text = "I love hugging faces"
    result = classify_text(sample_text)
    print(result)
    print("Your statement is ",result [0][0]["score"],"with sentiment",result [0][0]["label"])
    print("Your statement is ",result [0][1]["score"],"with sentiment",result [0][1]["label"])
    
