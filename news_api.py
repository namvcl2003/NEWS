"""
News API Server - API phục vụ tin tức đã được tóm tắt
Sử dụng FastAPI để cung cấp REST API endpoints
"""

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from pymongo import MongoClient, DESCENDING
from pymongo.errors import ConnectionFailure
import logging
import os
from enum import Enum

# Cấu hình logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ========================= CONFIGURATION =========================
MONGODB_CONNECTION = os.getenv(
    "MONGODB_CONNECTION",
    "mongodb+srv://namvn18800_db:0968271051Tn@cluster0.omaivak.mongodb.net/"
)
DATABASE_NAME = os.getenv("DATABASE_NAME", "news_database")
API_VERSION = "v1"
API_TITLE = "Vietnamese News Summarization API"
API_DESCRIPTION = """
API cung cấp tin tức đã được tóm tắt từ VnExpress và Dân Trí.

## Tính năng chính:
- Lấy danh sách tin tức tóm tắt
- Tìm kiếm tin tức
- Lọc theo nguồn, chuyên mục
- Thống kê và phân tích
- Cập nhật real-time
"""

# ========================= MODELS =========================

class NewsSource(str, Enum):
    DANTRI = "dantri"
    VNEXPRESS = "vnexpress"
    ALL = "all"

class SortOrder(str, Enum):
    NEWEST = "newest"
    OLDEST = "oldest"
    CONFIDENCE = "confidence"

class SummarizedNewsResponse(BaseModel):
    id: str
    url: str
    source: str
    title: str
    summary: str
    key_points: List[str]
    category: str
    tags: List[str]
    author: Optional[str]
    publish_date: Optional[str]
    image_url: Optional[str]
    confidence_score: float
    summarization_timestamp: str

class NewsListResponse(BaseModel):
    total: int
    page: int
    per_page: int
    total_pages: int
    data: List[SummarizedNewsResponse]

class CategoryStats(BaseModel):
    category: str
    count: int
    percentage: float

class SourceStats(BaseModel):
    source: str
    total_articles: int
    total_summarized: int
    coverage_percentage: float
    categories: List[CategoryStats]

class StatisticsResponse(BaseModel):
    total_articles: int
    total_summarized: int
    overall_coverage: float
    sources: List[SourceStats]
    last_update: str
    update_frequency_minutes: int

class SearchRequest(BaseModel):
    keyword: str = Field(..., min_length=1, max_length=100)
    source: Optional[NewsSource] = NewsSource.ALL
    category: Optional[str] = None
    limit: int = Field(default=20, ge=1, le=100)

class SystemStatus(BaseModel):
    status: str
    database_connected: bool
    total_articles: int
    total_summarized: int
    last_crawl: Optional[str]
    last_summarization: Optional[str]
    uptime_hours: float

# ========================= DATABASE CONNECTION =========================

class DatabaseManager:
    """Quản lý kết nối và truy vấn MongoDB"""
    
    def __init__(self):
        self.client = None
        self.db = None
        self.articles_collection = None
        self.summaries_collection = None
        self.system_collection = None
        self.connect()
    
    def connect(self):
        """Kết nối đến MongoDB"""
        try:
            self.client = MongoClient(MONGODB_CONNECTION)
            self.client.admin.command('ping')
            self.db = self.client[DATABASE_NAME]
            
            # Collections
            self.articles_collection = self.db['news_articles']
            self.summaries_collection = self.db['summarized_articles']
            self.system_collection = self.db['system_status']
            
            logger.info(f"✅ Connected to MongoDB: {DATABASE_NAME}")
            
        except ConnectionFailure as e:
            logger.error(f"❌ Failed to connect to MongoDB: {e}")
            raise
    
    def get_summaries(self, 
                     page: int = 1,
                     per_page: int = 20,
                     source: str = None,
                     category: str = None,
                     sort_order: str = "newest") -> Dict:
        """Lấy danh sách tin tức đã tóm tắt với phân trang"""
        
        # Build query
        query = {}
        if source and source != "all":
            query["source"] = source
        if category:
            query["category"] = category
        
        # Sorting
        sort_field = "summarization_timestamp"
        sort_direction = DESCENDING
        
        if sort_order == "oldest":
            sort_direction = 1
        elif sort_order == "confidence":
            sort_field = "confidence_score"
        
        # Calculate pagination
        skip = (page - 1) * per_page
        
        # Get total count
        total = self.summaries_collection.count_documents(query)
        
        # Get paginated results
        cursor = self.summaries_collection.find(query)\
            .sort(sort_field, sort_direction)\
            .skip(skip)\
            .limit(per_page)
        
        articles = list(cursor)
        
        return {
            "total": total,
            "page": page,
            "per_page": per_page,
            "total_pages": (total + per_page - 1) // per_page,
            "data": articles
        }
    
    def search_summaries(self, keyword: str, source: str = None, 
                        category: str = None, limit: int = 20) -> List[Dict]:
        """Tìm kiếm tin tức"""
        
        # Build search query
        search_query = {
            "$or": [
                {"title": {"$regex": keyword, "$options": "i"}},
                {"ai_summary": {"$regex": keyword, "$options": "i"}},
                {"key_points": {"$regex": keyword, "$options": "i"}}
            ]
        }
        
        # Add filters
        if source and source != "all":
            search_query["source"] = source
        if category:
            search_query["category"] = category
        
        # Execute search
        cursor = self.summaries_collection.find(search_query)\
            .sort("confidence_score", DESCENDING)\
            .limit(limit)
        
        return list(cursor)
    
    def get_article_by_id(self, article_id: str) -> Optional[Dict]:
        """Lấy chi tiết một bài báo"""
        return self.summaries_collection.find_one({"_id": article_id})
    
    def get_categories(self, source: str = None) -> List[Dict]:
        """Lấy danh sách chuyên mục"""
        pipeline = [
            {"$group": {
                "_id": "$category",
                "count": {"$sum": 1}
            }},
            {"$sort": {"count": -1}}
        ]
        
        if source and source != "all":
            pipeline.insert(0, {"$match": {"source": source}})
        
        return list(self.summaries_collection.aggregate(pipeline))
    
    def get_statistics(self) -> Dict:
        """Lấy thống kê tổng quan"""
        
        # Thống kê từng nguồn
        source_stats = []
        
        for source in ["dantri", "vnexpress"]:
            total_articles = self.articles_collection.count_documents({"source": source})
            total_summarized = self.summaries_collection.count_documents({"source": source})
            
            # Thống kê theo category
            category_pipeline = [
                {"$match": {"source": source}},
                {"$group": {
                    "_id": "$category",
                    "count": {"$sum": 1}
                }},
                {"$sort": {"count": -1}}
            ]
            
            categories = list(self.summaries_collection.aggregate(category_pipeline))
            category_stats = []
            
            for cat in categories:
                category_stats.append({
                    "category": cat["_id"],
                    "count": cat["count"],
                    "percentage": (cat["count"] / total_summarized * 100) if total_summarized > 0 else 0
                })
            
            source_stats.append({
                "source": source,
                "total_articles": total_articles,
                "total_summarized": total_summarized,
                "coverage_percentage": (total_summarized / total_articles * 100) if total_articles > 0 else 0,
                "categories": category_stats
            })
        
        # Thống kê tổng
        total_articles = self.articles_collection.count_documents({})
        total_summarized = self.summaries_collection.count_documents({})
        
        # Lấy thông tin cập nhật gần nhất
        last_summary = self.summaries_collection.find_one(
            {}, sort=[("summarization_timestamp", DESCENDING)]
        )
        
        return {
            "total_articles": total_articles,
            "total_summarized": total_summarized,
            "overall_coverage": (total_summarized / total_articles * 100) if total_articles > 0 else 0,
            "sources": source_stats,
            "last_update": last_summary["summarization_timestamp"] if last_summary else None,
            "update_frequency_minutes": 30  # Configured update frequency
        }
    
    def get_trending_topics(self, hours: int = 24, limit: int = 10) -> List[Dict]:
        """Lấy các chủ đề hot trong N giờ gần nhất"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        cutoff_str = cutoff_time.strftime('%Y-%m-%d %H:%M:%S')
        
        pipeline = [
            {"$match": {"summarization_timestamp": {"$gte": cutoff_str}}},
            {"$unwind": "$tags"},
            {"$group": {
                "_id": "$tags",
                "count": {"$sum": 1},
                "articles": {"$push": {
                    "title": "$title",
                    "id": "$_id"
                }}
            }},
            {"$sort": {"count": -1}},
            {"$limit": limit}
        ]
        
        return list(self.summaries_collection.aggregate(pipeline))
    
    def get_system_status(self) -> Dict:
        """Lấy trạng thái hệ thống"""
        status_doc = self.system_collection.find_one({"_id": "system_status"})
        
        return {
            "status": "operational",
            "database_connected": self.client is not None,
            "total_articles": self.articles_collection.count_documents({}),
            "total_summarized": self.summaries_collection.count_documents({}),
            "last_crawl": status_doc.get("last_crawl") if status_doc else None,
            "last_summarization": status_doc.get("last_summarization") if status_doc else None,
            "uptime_hours": status_doc.get("uptime_hours", 0) if status_doc else 0
        }
    
    def update_system_status(self, field: str, value: Any):
        """Cập nhật trạng thái hệ thống"""
        self.system_collection.update_one(
            {"_id": "system_status"},
            {"$set": {field: value}},
            upsert=True
        )

# ========================= API INITIALIZATION =========================

app = FastAPI(
    title=API_TITLE,
    description=API_DESCRIPTION,
    version=API_VERSION,
    docs_url=f"/api/{API_VERSION}/docs",
    redoc_url=f"/api/{API_VERSION}/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure theo domain thực tế
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database instance
db_manager = DatabaseManager()

# ========================= HELPER FUNCTIONS =========================

def format_article_response(article: Dict) -> SummarizedNewsResponse:
    """Format article data cho response"""
    return SummarizedNewsResponse(
        id=str(article["_id"]),
        url=article.get("url", ""),
        source=article.get("source", ""),
        title=article.get("title", ""),
        summary=article.get("ai_summary", ""),
        key_points=article.get("key_points", []),
        category=article.get("category", ""),
        tags=article.get("tags", []),
        author=article.get("author"),
        publish_date=article.get("publish_date"),
        image_url=article.get("image_url"),
        confidence_score=article.get("confidence_score", 0),
        summarization_timestamp=article.get("summarization_timestamp", "")
    )

# ========================= API ENDPOINTS =========================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Vietnamese News Summarization API",
        "version": API_VERSION,
        "documentation": f"/api/{API_VERSION}/docs"
    }

@app.get(f"/api/{API_VERSION}/status", response_model=SystemStatus)
async def get_status():
    """Kiểm tra trạng thái hệ thống"""
    try:
        status = db_manager.get_system_status()
        return SystemStatus(**status)
    except Exception as e:
        logger.error(f"Error getting system status: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get(f"/api/{API_VERSION}/news", response_model=NewsListResponse)
async def get_news(
    page: int = Query(1, ge=1),
    per_page: int = Query(20, ge=1, le=100),
    source: NewsSource = Query(NewsSource.ALL),
    category: Optional[str] = Query(None),
    sort: SortOrder = Query(SortOrder.NEWEST)
):
    """
    Lấy danh sách tin tức đã tóm tắt
    
    - **page**: Số trang (bắt đầu từ 1)
    - **per_page**: Số bài mỗi trang (tối đa 100)
    - **source**: Nguồn tin (dantri, vnexpress, all)
    - **category**: Lọc theo chuyên mục
    - **sort**: Sắp xếp (newest, oldest, confidence)
    """
    try:
        result = db_manager.get_summaries(
            page=page,
            per_page=per_page,
            source=source.value if source != NewsSource.ALL else None,
            category=category,
            sort_order=sort.value
        )
        
        # Format response
        formatted_data = [format_article_response(article) for article in result["data"]]
        
        return NewsListResponse(
            total=result["total"],
            page=result["page"],
            per_page=result["per_page"],
            total_pages=result["total_pages"],
            data=formatted_data
        )
        
    except Exception as e:
        logger.error(f"Error fetching news: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get(f"/api/{API_VERSION}/news/{{article_id}}", response_model=SummarizedNewsResponse)
async def get_article(article_id: str):
    """Lấy chi tiết một bài báo theo ID"""
    try:
        article = db_manager.get_article_by_id(article_id)
        
        if not article:
            raise HTTPException(status_code=404, detail="Article not found")
        
        return format_article_response(article)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching article: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post(f"/api/{API_VERSION}/search")
async def search_news(request: SearchRequest):
    """
    Tìm kiếm tin tức
    
    Body request:
    - **keyword**: Từ khóa tìm kiếm
    - **source**: Nguồn tin (optional)
    - **category**: Chuyên mục (optional)
    - **limit**: Số kết quả tối đa
    """
    try:
        results = db_manager.search_summaries(
            keyword=request.keyword,
            source=request.source.value if request.source != NewsSource.ALL else None,
            category=request.category,
            limit=request.limit
        )
        
        formatted_results = [format_article_response(article) for article in results]
        
        return {
            "keyword": request.keyword,
            "total": len(formatted_results),
            "results": formatted_results
        }
        
    except Exception as e:
        logger.error(f"Error searching news: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get(f"/api/{API_VERSION}/categories")
async def get_categories(source: NewsSource = Query(NewsSource.ALL)):
    """Lấy danh sách chuyên mục và số lượng bài"""
    try:
        categories = db_manager.get_categories(
            source=source.value if source != NewsSource.ALL else None
        )
        
        return {
            "source": source.value,
            "categories": [
                {"name": cat["_id"], "count": cat["count"]} 
                for cat in categories if cat["_id"]
            ]
        }
        
    except Exception as e:
        logger.error(f"Error fetching categories: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get(f"/api/{API_VERSION}/statistics", response_model=StatisticsResponse)
async def get_statistics():
    """Lấy thống kê tổng quan hệ thống"""
    try:
        stats = db_manager.get_statistics()
        return StatisticsResponse(**stats)
        
    except Exception as e:
        logger.error(f"Error fetching statistics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get(f"/api/{API_VERSION}/trending")
async def get_trending(
    hours: int = Query(24, ge=1, le=168),
    limit: int = Query(10, ge=1, le=50)
):
    """
    Lấy các chủ đề trending
    
    - **hours**: Số giờ gần nhất (tối đa 168 = 7 ngày)
    - **limit**: Số chủ đề tối đa
    """
    try:
        trending = db_manager.get_trending_topics(hours=hours, limit=limit)
        
        return {
            "period_hours": hours,
            "topics": [
                {
                    "topic": topic["_id"],
                    "count": topic["count"],
                    "sample_articles": topic["articles"][:3]
                }
                for topic in trending
            ]
        }
        
    except Exception as e:
        logger.error(f"Error fetching trending topics: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post(f"/api/{API_VERSION}/trigger-update")
async def trigger_update(background_tasks: BackgroundTasks):
    """
    Trigger cập nhật thủ công (chỉ dành cho admin)
    Endpoint này nên được bảo vệ bằng authentication trong production
    """
    # TODO: Add authentication check here
    
    def update_task():
        try:
            # Import và chạy crawler + summarizer
            import subprocess
            subprocess.run(["python", "news_scheduler.py", "--mode", "once"])
            db_manager.update_system_status("last_manual_update", datetime.now().isoformat())
        except Exception as e:
            logger.error(f"Error in manual update: {e}")
    
    background_tasks.add_task(update_task)
    
    return {
        "message": "Update triggered successfully",
        "status": "processing"
    }

@app.get(f"/api/{API_VERSION}/health")
async def health_check():
    """Health check endpoint cho monitoring"""
    try:
        # Ping database
        db_manager.client.admin.command('ping')
        
        return {
            "status": "healthy",
            "database": "connected",
            "timestamp": datetime.now().isoformat()
        }
    except:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "database": "disconnected",
                "timestamp": datetime.now().isoformat()
            }
        )

# ========================= ERROR HANDLERS =========================

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"detail": "Resource not found"}
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

# ========================= STARTUP/SHUTDOWN =========================

@app.on_event("startup")
async def startup_event():
    """Khởi động ứng dụng"""
    logger.info(f"🚀 Starting {API_TITLE} {API_VERSION}")
    logger.info(f"📚 Documentation available at /api/{API_VERSION}/docs")

@app.on_event("shutdown")
async def shutdown_event():
    """Đóng kết nối khi shutdown"""
    if db_manager.client:
        db_manager.client.close()
    logger.info("👋 Application shutdown")

# ========================= MAIN =========================

if __name__ == "__main__":
    import uvicorn
    
    # Cấu hình server
    PORT = int(os.getenv("PORT", 8000))
    HOST = os.getenv("HOST", "0.0.0.0")
    RELOAD = os.getenv("RELOAD", "true").lower() == "true"
    
    logger.info(f"Starting server on {HOST}:{PORT}")
    
    uvicorn.run(
        "news_api:app",
        host=HOST,
        port=PORT,
        reload=RELOAD,
        log_level="info"
    )