from fastapi import FastAPI

app = FastAPI()

@app.get("/")
async def health():
    return {"status": "ok"}



if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", port=5000, reload=True)