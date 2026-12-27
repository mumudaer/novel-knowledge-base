"""
FastAPI 主应用
提供小说知识库的 REST API 接口
"""
import hmac
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes import worldbuilding, character, plot, style, excerpt, creative

app = FastAPI(
    title="小说知识库 API",
    description="为小说创作全流程提供知识库查询服务",
    version="2.0.0",
)


def _load_cors_origins():
    """允许的前端来源，默认仅本机开发端口；可用 NOVEL_KB_CORS_ORIGINS 逗号分隔覆盖。"""
    raw = os.environ.get("NOVEL_KB_CORS_ORIGINS")
    if raw is None:
        raw = (
            "http://localhost:3000,http://127.0.0.1:3000,"
            "http://localhost:5173,http://127.0.0.1:5173"
        )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


# CORS 配置：不使用 "*" + allow_credentials=True 的非法组合
app.add_middleware(
    CORSMiddleware,
    allow_origins=_load_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def optional_api_key_auth(request: Request, call_next):
    """可选 API Key 鉴权：设置 NOVEL_KB_API_KEY 后生效，未设置时保持本地免鉴权。"""
    api_key = os.environ.get("NOVEL_KB_API_KEY", "")
    public_paths = {"/", "/health", "/docs", "/redoc", "/openapi.json"}
    # CORS 预检 OPTIONS 请求不带自定义头，必须放行，否则浏览器跨域调用全部失败
    if api_key and request.method != "OPTIONS" and request.url.path not in public_paths:
        provided = request.headers.get("X-API-Key", "") or request.query_params.get(
            "api_key", ""
        )
        if not hmac.compare_digest(provided, api_key):
            return JSONResponse(status_code=401, content={"detail": "Invalid API key"})
    return await call_next(request)

# 注册路由
app.include_router(worldbuilding.router, prefix="/api/worldbuilding", tags=["世界观"])
app.include_router(character.router, prefix="/api/character", tags=["人物"])
app.include_router(plot.router, prefix="/api/plot", tags=["大纲/细纲"])
app.include_router(style.router, prefix="/api/style", tags=["写作风格"])
app.include_router(excerpt.router, prefix="/api/excerpt", tags=["样本库"])
app.include_router(creative.router, prefix="/api/kb", tags=["知识库搜索"])


@app.get("/")
def root():
    return {
        "message": "小说知识库 API",
        "version": "1.0.0",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}
