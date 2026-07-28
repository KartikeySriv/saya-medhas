from fastapi import FastAPI

app = FastAPI(title="SAYA Medhas")


@app.get("/")
def home():
    return {"message": "SAYA Medhas API Running"}