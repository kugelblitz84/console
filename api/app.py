from fastapi import FastAPI

from api.routers import router

app = FastAPI()
app.include_router(router)


@app.get("/")
async def health():
    return {"status": "ok"}

