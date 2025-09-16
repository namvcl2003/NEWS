
import logging
from datetime import datetime
from typing import List, Dict, Optional
import hashlib
import time
from pymongo import MongoClient, UpdateOne
from pymongo.errors import ConnectionFailure, BulkWriteError
import re
from transformers import pipeline
import torch

# Cấu hình logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SummarizedArticle:
    """Class để lưu thông tin bài báo đã tóm tắt"""
    def __init__(self):
        self.id = ""
        self.original_id = ""  # ID của bài báo gốc
        self.url = ""
        self.source = ""
        self.title = ""
        self.original_summary = ""  # Tóm tắt gốc từ báo
        self.ai_summary = ""  # Tóm tắt bằng AI
        self.key_points = []  # Các điểm chính
        self.content_length = 0  # Độ dài nội dung gốc
        self.summary_length = 0  # Độ dài tóm tắt
        self.category = ""
        self.tags = []
        self.author = ""
        self.publish_date = ""
        self.image_url = ""
        self.summarization_timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.summarization_method = ""  # Phương pháp tóm tắt (AI model hoặc extractive)
        self.confidence_score = 0.0  # Độ tin cậy của tóm tắt
    
    def to_dict(self) -> Dict:
        """Chuyển đổi object thành dictionary cho MongoDB"""
        return {
            "_id": self.id,
            "original_id": self.original_id,
            "url": self.url,
            "source": self.source,
            "title": self.title,
            "original_summary": self.original_summary,
            "ai_summary": self.ai_summary,
            "key_points": self.key_points,
            "content_length": self.content_length,
            "summary_length": self.summary_length,
            "category": self.category,
            "tags": self.tags,
            "author": self.author,
            "publish_date": self.publish_date,
            "image_url": self.image_url,
            "summarization_timestamp": self.summarization_timestamp,
            "summarization_method": self.summarization_method,
            "confidence_score": self.confidence_score
        }

class TextSummarizer:
    """Class xử lý tóm tắt văn bản"""
    
    def __init__(self, use_ai_model: bool = True):
        self.use_ai_model = use_ai_model
        self.summarizer = None
        
        if use_ai_model:
            try:
                # Sử dụng model tiếng Việt hoặc multilingual
                # Có thể thay đổi model tùy theo nhu cầu
                device = 0 if torch.cuda.is_available() else -1
                self.summarizer = pipeline(
                    "summarization",
                    model="VietAI/vit5-base-vietnamese-summarization",
                    device=device
                )
                logger.info("✅ Loaded AI summarization model")
            except Exception as e:
                logger.warning(f"⚠️ Could not load AI model, falling back to extractive summarization: {e}")
                self.use_ai_model = False
    
    def summarize_with_ai(self, text: str, max_length: int = 150, min_length: int = 50) -> str:
        """Tóm tắt sử dụng AI model"""
        try:
            if not text or len(text) < 100:
                return text
            
            # Giới hạn độ dài input để tránh lỗi
            max_input_length = 1024
            if len(text) > max_input_length:
                text = text[:max_input_length]
            
            # Tóm tắt
            summary = self.summarizer(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False
            )
            
            return summary[0]['summary_text']
        except Exception as e:
            logger.error(f"Error in AI summarization: {e}")
            return self.extractive_summarize(text, max_sentences=3)
    
    def extractive_summarize(self, text: str, max_sentences: int = 3) -> str:
        """Tóm tắt trích xuất (fallback method)"""
        if not text:
            return ""
        
        # Tách thành câu
        sentences = re.split(r'[.!?]\s+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        if len(sentences) <= max_sentences:
            return ' '.join(sentences)
        
        # Tính điểm cho mỗi câu dựa trên từ khóa quan trọng
        word_freq = {}
        for sentence in sentences:
            words = sentence.lower().split()
            for word in words:
                if len(word) > 3:  # Bỏ qua từ ngắn
                    word_freq[word] = word_freq.get(word, 0) + 1
        
        # Tính điểm câu
        sentence_scores = {}
        for sentence in sentences:
            score = 0
            words = sentence.lower().split()
            for word in words:
                if word in word_freq:
                    score += word_freq[word]
            sentence_scores[sentence] = score
        
        # Lấy câu có điểm cao nhất
        top_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)[:max_sentences]
        
        # Sắp xếp lại theo thứ tự xuất hiện ban đầu
        summary_sentences = []
        for sentence in sentences:
            if any(sentence == s[0] for s in top_sentences):
                summary_sentences.append(sentence)
                if len(summary_sentences) >= max_sentences:
                    break
        
        return '. '.join(summary_sentences) + '.'
    
    def extract_key_points(self, text: str, max_points: int = 5) -> List[str]:
        """Trích xuất các điểm chính từ văn bản"""
        if not text:
            return []
        
        # Tìm các câu có chứa số liệu, phần trăm, hoặc từ khóa quan trọng
        key_patterns = [
            r'\d+\s*(phần trăm|%)',  # Phần trăm
            r'\d+\s*(tỷ|triệu|nghìn)',  # Số liệu tiền
            r'(tăng|giảm)\s*\d+',  # Tăng giảm
            r'(đầu tiên|quan trọng|chính|lớn nhất|cao nhất)',  # Từ khóa quan trọng
        ]
        
        sentences = re.split(r'[.!?]\s+', text)
        key_points = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 20:
                continue
            
            # Kiểm tra xem câu có chứa pattern quan trọng không
            is_key = False
            for pattern in key_patterns:
                if re.search(pattern, sentence.lower()):
                    is_key = True
                    break
            
            if is_key and sentence not in key_points:
                key_points.append(sentence)
                if len(key_points) >= max_points:
                    break
        
        # Nếu không đủ key points, lấy các câu đầu
        if len(key_points) < 3:
            for sentence in sentences[:5]:
                if len(sentence) > 30 and sentence not in key_points:
                    key_points.append(sentence)
                    if len(key_points) >= max_points:
                        break
        
        return key_points[:max_points]
    
    def summarize(self, text: str, method: str = "auto") -> Dict:
        """Tóm tắt văn bản với phương pháp được chỉ định"""
        result = {
            "summary": "",
            "key_points": [],
            "method": "",
            "confidence": 0.0
        }
        
        if not text or len(text) < 50:
            result["summary"] = text
            result["method"] = "too_short"
            result["confidence"] = 1.0
            return result
        
        # Chọn phương pháp tóm tắt
        if method == "auto":
            if self.use_ai_model and len(text) > 200:
                method = "ai"
            else:
                method = "extractive"
        
        # Thực hiện tóm tắt
        if method == "ai" and self.use_ai_model:
            result["summary"] = self.summarize_with_ai(text)
            result["method"] = "ai_model"
            result["confidence"] = 0.85
        else:
            result["summary"] = self.extractive_summarize(text)
            result["method"] = "extractive"
            result["confidence"] = 0.7
        
        # Trích xuất key points
        result["key_points"] = self.extract_key_points(text)
        
        return result

class NewsSummarizationPipeline:
    """Pipeline chính để xử lý tóm tắt tin tức từ MongoDB"""
    
    def __init__(self, connection_string: str, database_name: str = "news_database", use_ai: bool = True):
        self.connection_string = connection_string
        self.database_name = database_name
        self.client = None
        self.db = None
        self.articles_collection = None
        self.summaries_collection = None
        self.summarizer = TextSummarizer(use_ai_model=use_ai)
        self.connect()
    
    def connect(self):
        """Kết nối đến MongoDB"""
        try:
            self.client = MongoClient(self.connection_string)
            self.client.admin.command('ping')
            self.db = self.client[self.database_name]
            
            # Collection gốc chứa bài báo
            self.articles_collection = self.db['news_articles']
            
            # Collection mới chứa bài báo đã tóm tắt
            self.summaries_collection = self.db['summarized_articles']
            
            # Tạo indexes
            self.summaries_collection.create_index("original_id", unique=True)
            self.summaries_collection.create_index("source")
            self.summaries_collection.create_index("category")
            self.summaries_collection.create_index("summarization_timestamp")
            self.summaries_collection.create_index([("ai_summary", "text")])
            
            logger.info(f"✅ Connected to MongoDB: {self.database_name}")
            
        except ConnectionFailure as e:
            logger.error(f"❌ Failed to connect to MongoDB: {e}")
            raise
    
    def get_unsummarized_articles(self, limit: int = 100, source: str = None) -> List[Dict]:
        """Lấy các bài báo chưa được tóm tắt"""
        # Lấy danh sách ID đã tóm tắt
        summarized_ids = list(self.summaries_collection.distinct("original_id"))
        
        # Query để lấy bài chưa tóm tắt
        query = {"_id": {"$nin": summarized_ids}}
        if source:
            query["source"] = source
        
        cursor = self.articles_collection.find(query).limit(limit)
        return list(cursor)
    
    def process_article(self, article: Dict) -> Optional[SummarizedArticle]:
        """Xử lý và tóm tắt một bài báo"""
        try:
            summarized = SummarizedArticle()
            
            # Copy thông tin cơ bản
            summarized.original_id = str(article['_id'])
            summarized.id = f"summary_{article['_id']}"
            summarized.url = article.get('url', '')
            summarized.source = article.get('source', '')
            summarized.title = article.get('title', '')
            summarized.original_summary = article.get('summary', '')
            summarized.category = article.get('category', '')
            summarized.tags = article.get('tags', [])
            summarized.author = article.get('author', '')
            summarized.publish_date = article.get('publish_date', '')
            summarized.image_url = article.get('image_url', '')
            
            # Lấy nội dung để tóm tắt
            content = article.get('content', '')
            if not content:
                content = article.get('summary', '')
            
            if not content:
                logger.warning(f"No content to summarize for article: {summarized.title}")
                return None
            
            # Thực hiện tóm tắt
            summarized.content_length = len(content)
            
            summary_result = self.summarizer.summarize(content)
            summarized.ai_summary = summary_result['summary']
            summarized.key_points = summary_result['key_points']
            summarized.summarization_method = summary_result['method']
            summarized.confidence_score = summary_result['confidence']
            summarized.summary_length = len(summarized.ai_summary)
            
            # Kiểm tra chất lượng tóm tắt
            if summarized.ai_summary and len(summarized.ai_summary) > 20:
                logger.info(f"✅ Summarized: {summarized.title[:50]}... ({summarized.summarization_method})")
                return summarized
            else:
                logger.warning(f"❌ Poor quality summary for: {summarized.title[:50]}...")
                return None
                
        except Exception as e:
            logger.error(f"Error processing article {article.get('_id')}: {e}")
            return None
    
    def save_summarized_article(self, article: SummarizedArticle) -> bool:
        """Lưu bài báo đã tóm tắt vào MongoDB"""
        try:
            self.summaries_collection.replace_one(
                {"original_id": article.original_id},
                article.to_dict(),
                upsert=True
            )
            return True
        except Exception as e:
            logger.error(f"Error saving summarized article: {e}")
            return False
    
    def batch_summarize(self, batch_size: int = 50, source: str = None, max_articles: int = None) -> Dict:
        """Tóm tắt hàng loạt bài báo"""
        stats = {
            "processed": 0,
            "successful": 0,
            "failed": 0,
            "skipped": 0,
            "start_time": datetime.now()
        }
        
        total_processed = 0
        
        while True:
            # Lấy batch bài báo chưa tóm tắt
            articles = self.get_unsummarized_articles(batch_size, source)
            
            if not articles:
                logger.info("No more articles to summarize")
                break
            
            logger.info(f"Processing batch of {len(articles)} articles...")
            
            for article in articles:
                if max_articles and total_processed >= max_articles:
                    break
                
                # Xử lý từng bài
                summarized = self.process_article(article)
                
                if summarized:
                    if self.save_summarized_article(summarized):
                        stats["successful"] += 1
                    else:
                        stats["failed"] += 1
                else:
                    stats["skipped"] += 1
                
                stats["processed"] += 1
                total_processed += 1
                
                # Log tiến trình
                if stats["processed"] % 10 == 0:
                    logger.info(f"Progress: {stats['processed']} processed, "
                              f"{stats['successful']} successful, "
                              f"{stats['failed']} failed, "
                              f"{stats['skipped']} skipped")
                
                # Delay nhỏ để tránh overload
                time.sleep(0.1)
            
            if max_articles and total_processed >= max_articles:
                break
        
        # Thống kê cuối cùng
        stats["end_time"] = datetime.now()
        stats["duration"] = (stats["end_time"] - stats["start_time"]).total_seconds()
        
        return stats
    
    def get_summarization_statistics(self) -> Dict:
        """Lấy thống kê về quá trình tóm tắt"""
        pipeline = [
            {
                "$group": {
                    "_id": {
                        "source": "$source",
                        "category": "$category",
                        "method": "$summarization_method"
                    },
                    "count": {"$sum": 1},
                    "avg_content_length": {"$avg": "$content_length"},
                    "avg_summary_length": {"$avg": "$summary_length"},
                    "avg_confidence": {"$avg": "$confidence_score"}
                }
            }
        ]
        
        stats = list(self.summaries_collection.aggregate(pipeline))
        
        total_summaries = self.summaries_collection.count_documents({})
        total_articles = self.articles_collection.count_documents({})
        
        return {
            "total_articles": total_articles,
            "total_summaries": total_summaries,
            "coverage_percentage": (total_summaries / total_articles * 100) if total_articles > 0 else 0,
            "detailed_stats": stats
        }
    
    def search_summaries(self, keyword: str, limit: int = 20) -> List[Dict]:
        """Tìm kiếm trong các bài đã tóm tắt"""
        query = {
            "$or": [
                {"title": {"$regex": keyword, "$options": "i"}},
                {"ai_summary": {"$regex": keyword, "$options": "i"}},
                {"key_points": {"$regex": keyword, "$options": "i"}}
            ]
        }
        
        cursor = self.summaries_collection.find(query).limit(limit)
        return list(cursor)
    
    def get_recent_summaries(self, limit: int = 10, source: str = None) -> List[Dict]:
        """Lấy các bài tóm tắt gần đây"""
        query = {}
        if source:
            query["source"] = source
        
        cursor = self.summaries_collection.find(query)\
            .sort("summarization_timestamp", -1)\
            .limit(limit)
        
        return list(cursor)
    
    def export_summaries_for_api(self, filters: Dict = None) -> List[Dict]:
        """Export data cho API với format phù hợp"""
        query = filters or {}
        
        # Projection để chỉ lấy các field cần thiết cho API
        projection = {
            "_id": 1,
            "url": 1,
            "source": 1,
            "title": 1,
            "ai_summary": 1,
            "key_points": 1,
            "category": 1,
            "tags": 1,
            "author": 1,
            "publish_date": 1,
            "image_url": 1,
            "confidence_score": 1
        }
        
        cursor = self.summaries_collection.find(query, projection)
        
        # Format lại data cho API
        api_data = []
        for doc in cursor:
            api_doc = {
                "id": str(doc["_id"]),
                "url": doc.get("url", ""),
                "source": doc.get("source", ""),
                "title": doc.get("title", ""),
                "summary": doc.get("ai_summary", ""),
                "keyPoints": doc.get("key_points", []),
                "category": doc.get("category", ""),
                "tags": doc.get("tags", []),
                "author": doc.get("author", ""),
                "publishDate": doc.get("publish_date", ""),
                "imageUrl": doc.get("image_url", ""),
                "confidence": doc.get("confidence_score", 0)
            }
            api_data.append(api_doc)
        
        return api_data
    
    def close_connection(self):
        """Đóng kết nối MongoDB"""
        if self.client:
            self.client.close()
            logger.info("🔒 MongoDB connection closed")

# Hàm utility để chạy pipeline
def run_summarization_pipeline(connection_string: str, 
                              batch_size: int = 50,
                              source: str = None,
                              max_articles: int = None,
                              use_ai: bool = True):
    """Hàm chính để chạy pipeline tóm tắt"""
    
    logger.info("🚀 Starting News Summarization Pipeline")
    logger.info("="*60)
    
    try:
        # Khởi tạo pipeline
        pipeline = NewsSummarizationPipeline(
            connection_string=connection_string,
            use_ai=use_ai
        )
        
        # Hiển thị thống kê ban đầu
        initial_stats = pipeline.get_summarization_statistics()
        logger.info(f"📊 Initial Statistics:")
        logger.info(f"  Total articles: {initial_stats['total_articles']}")
        logger.info(f"  Already summarized: {initial_stats['total_summaries']}")
        logger.info(f"  Coverage: {initial_stats['coverage_percentage']:.1f}%")
        
        # Chạy batch summarization
        logger.info(f"\n🔄 Starting batch summarization...")
        if source:
            logger.info(f"  Source filter: {source}")
        if max_articles:
            logger.info(f"  Max articles to process: {max_articles}")
        
        results = pipeline.batch_summarize(
            batch_size=batch_size,
            source=source,
            max_articles=max_articles
        )
        
        # Hiển thị kết quả
        logger.info(f"\n✅ Summarization Complete!")
        logger.info(f"  Processed: {results['processed']}")
        logger.info(f"  Successful: {results['successful']}")
        logger.info(f"  Failed: {results['failed']}")
        logger.info(f"  Skipped: {results['skipped']}")
        logger.info(f"  Duration: {results['duration']:.2f} seconds")
        
        # Thống kê cuối cùng
        final_stats = pipeline.get_summarization_statistics()
        logger.info(f"\n📊 Final Statistics:")
        logger.info(f"  Total summaries: {final_stats['total_summaries']}")
        logger.info(f"  Coverage: {final_stats['coverage_percentage']:.1f}%")
        
        # Hiển thị một vài mẫu
        recent = pipeline.get_recent_summaries(3)
        if recent:
            logger.info(f"\n📰 Sample Recent Summaries:")
            for i, summary in enumerate(recent, 1):
                logger.info(f"\n  [{i}] {summary['title'][:60]}...")
                logger.info(f"      Summary: {summary['ai_summary'][:100]}...")
                logger.info(f"      Method: {summary['summarization_method']}")
                logger.info(f"      Confidence: {summary['confidence_score']:.2f}")
        
        # Export sample cho API
        api_data = pipeline.export_summaries_for_api({"source": "dantri"})[:2]
        if api_data:
            logger.info(f"\n🔌 Sample API Export:")
            for item in api_data:
                logger.info(f"  - {item['title'][:50]}...")
                logger.info(f"    Summary: {item['summary'][:80]}...")
        
        pipeline.close_connection()
        
    except Exception as e:
        logger.error(f"❌ Pipeline error: {e}")
        raise

# Example usage
if __name__ == "__main__":
    # MongoDB connection string
    MONGODB_CONNECTION = "mongodb+srv://namvn18800_db:0968271051Tn@cluster0.omaivak.mongodb.net/"
    
    print("📰 News Summarization System")
    print("="*60)
    print("\nOptions:")
    print("1. Summarize new articles (AI model)")
    print("2. Summarize new articles (Extractive method)")
    print("3. View statistics only")
    print("4. Search summaries")
    print("5. Export data for API")
    
    choice = input("\nEnter your choice (1-5) [default: 1]: ").strip() or "1"
    
    if choice == "1":
        # Tóm tắt với AI model
        max_articles = input("How many articles to summarize? [default: all]: ").strip()
        max_articles = int(max_articles) if max_articles else None
        
        run_summarization_pipeline(
            connection_string=MONGODB_CONNECTION,
            batch_size=20,
            max_articles=max_articles,
            use_ai=True
        )
        
    elif choice == "2":
        # Tóm tắt với phương pháp extractive
        max_articles = input("How many articles to summarize? [default: all]: ").strip()
        max_articles = int(max_articles) if max_articles else None
        
        run_summarization_pipeline(
            connection_string=MONGODB_CONNECTION,
            batch_size=50,
            max_articles=max_articles,
            use_ai=False
        )
        
    elif choice == "3":
        # Xem thống kê
        pipeline = NewsSummarizationPipeline(MONGODB_CONNECTION)
        stats = pipeline.get_summarization_statistics()
        
        print(f"\n📊 Summarization Statistics:")
        print(f"Total articles: {stats['total_articles']}")
        print(f"Total summaries: {stats['total_summaries']}")
        print(f"Coverage: {stats['coverage_percentage']:.1f}%")
        
        print(f"\n📈 Detailed Statistics:")
        for stat in stats['detailed_stats'][:5]:
            print(f"\nSource: {stat['_id']['source']}")
            print(f"Category: {stat['_id']['category']}")
            print(f"Method: {stat['_id']['method']}")
            print(f"Count: {stat['count']}")
            print(f"Avg confidence: {stat['avg_confidence']:.2f}")
        
        pipeline.close_connection()
        
    elif choice == "4":
        # Tìm kiếm
        pipeline = NewsSummarizationPipeline(MONGODB_CONNECTION)
        keyword = input("Enter search keyword: ").strip()
        
        if keyword:
            results = pipeline.search_summaries(keyword, 5)
            print(f"\n🔍 Found {len(results)} summaries for '{keyword}':")
            
            for i, result in enumerate(results, 1):
                print(f"\n[{i}] {result['title']}")
                print(f"    Summary: {result['ai_summary'][:150]}...")
                print(f"    URL: {result['url']}")
        
        pipeline.close_connection()
        
    elif choice == "5":
        # Export cho API
        pipeline = NewsSummarizationPipeline(MONGODB_CONNECTION)
        
        source = input("Filter by source (dantri/vnexpress) [default: all]: ").strip()
        filters = {"source": source} if source else {}
        
        api_data = pipeline.export_summaries_for_api(filters)
        
        print(f"\n🔌 Exported {len(api_data)} summaries for API")
        
        # Lưu vào file JSON nếu cần
        save_to_file = input("Save to JSON file? (y/n) [default: n]: ").strip().lower()
        if save_to_file == 'y':
            import json
            filename = f"api_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(api_data, f, ensure_ascii=False, indent=2)
            print(f"✅ Saved to {filename}")
        
        pipeline.close_connection()
    
    print("\n✅ Operation completed!")