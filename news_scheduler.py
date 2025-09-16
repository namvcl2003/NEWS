"""
News Scheduler - Hệ thống tự động hóa crawl và tóm tắt tin tức
Quản lý và điều phối Crawformongo.py và news_summarizer.py
"""

import schedule
import time
import logging
import sys
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import subprocess
import json
import threading
import signal
from pymongo import MongoClient
import argparse

# Import các module đã có
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from Crawformongo import NewsCrawler
    from news_summarizer import NewsSummarizationPipeline
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure Crawformongo.py and news_summarizer.py are in the same directory")
    sys.exit(1)

# Cấu hình logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('news_scheduler.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ========================= CONFIGURATION =========================

class SchedulerConfig:
    """Cấu hình cho scheduler"""
    
    # MongoDB
    MONGODB_CONNECTION = os.getenv(
        "MONGODB_CONNECTION",
        "mongodb+srv://namvn18800_db:0968271051Tn@cluster0.omaivak.mongodb.net/"
    )
    DATABASE_NAME = os.getenv("DATABASE_NAME", "news_database")
    
    # Crawling settings
    CRAWL_INTERVAL_MINUTES = int(os.getenv("CRAWL_INTERVAL", "30"))  # Mặc định 30 phút
    ARTICLES_PER_CATEGORY = int(os.getenv("ARTICLES_PER_CATEGORY", "10"))
    
    # Summarization settings
    SUMMARIZE_INTERVAL_MINUTES = int(os.getenv("SUMMARIZE_INTERVAL", "35"))  # Chạy sau crawler 5 phút
    SUMMARIZE_BATCH_SIZE = int(os.getenv("SUMMARIZE_BATCH_SIZE", "20"))
    USE_AI_MODEL = os.getenv("USE_AI_MODEL", "false").lower() == "true"  # Mặc định dùng extractive
    
    # Categories to crawl
    DANTRI_CATEGORIES = [
        "xa-hoi", "kinh-doanh", "the-gioi", "the-thao",
        "giai-tri", "suc-khoe", "giao-duc", "phap-luat"
    ]
    
    VNEXPRESS_CATEGORIES = [
        "thoi-su", "kinh-doanh", "the-gioi", "the-thao",
        "giai-tri", "suc-khoe", "giao-duc", "phap-luat"
    ]
    
    # System settings
    MAX_RETRIES = 3
    RETRY_DELAY_SECONDS = 60
    ENABLE_NOTIFICATIONS = os.getenv("ENABLE_NOTIFICATIONS", "false").lower() == "true"
    
    # Performance settings
    CLEANUP_OLD_ARTICLES_DAYS = int(os.getenv("CLEANUP_DAYS", "30"))
    CLEANUP_INTERVAL_HOURS = int(os.getenv("CLEANUP_INTERVAL", "24"))

# ========================= TASK MANAGER =========================

class NewsTaskManager:
    """Quản lý các tác vụ crawl và tóm tắt"""
    
    def __init__(self, config: SchedulerConfig):
        self.config = config
        self.crawler = None
        self.summarizer = None
        self.db_client = None
        self.is_running = False
        self.task_history = []
        self.connect_database()
    
    def connect_database(self):
        """Kết nối database"""
        try:
            self.db_client = MongoClient(self.config.MONGODB_CONNECTION)
            self.db_client.admin.command('ping')
            self.db = self.db_client[self.config.DATABASE_NAME]
            logger.info("✅ Connected to MongoDB")
        except Exception as e:
            logger.error(f"❌ Failed to connect to MongoDB: {e}")
            raise
    
    def initialize_services(self):
        """Khởi tạo crawler và summarizer"""
        try:
            self.crawler = NewsCrawler(self.config.MONGODB_CONNECTION)
            self.summarizer = NewsSummarizationPipeline(
                self.config.MONGODB_CONNECTION,
                use_ai=self.config.USE_AI_MODEL
            )
            logger.info("✅ Services initialized")
        except Exception as e:
            logger.error(f"❌ Failed to initialize services: {e}")
            raise
    
    def crawl_news(self) -> Dict:
        """Thực hiện crawl tin tức"""
        logger.info("🔄 Starting news crawling task...")
        start_time = datetime.now()
        stats = {
            "task": "crawl",
            "start_time": start_time.isoformat(),
            "status": "running",
            "dantri": 0,
            "vnexpress": 0,
            "errors": []
        }
        
        try:
            # Initialize crawler if needed
            if not self.crawler:
                self.initialize_services()
            
            # Crawl Dantri
            logger.info("📰 Crawling Dantri...")
            dantri_articles = self.crawler.crawl_dantri(
                categories=self.config.DANTRI_CATEGORIES,
                limit_per_category=self.config.ARTICLES_PER_CATEGORY,
                save_to_db=True
            )
            stats["dantri"] = len(dantri_articles)
            
            # Short break
            time.sleep(5)
            
            # Crawl VnExpress
            logger.info("📰 Crawling VnExpress...")
            vnexpress_articles = self.crawler.crawl_vnexpress(
                categories=self.config.VNEXPRESS_CATEGORIES,
                limit_per_category=self.config.ARTICLES_PER_CATEGORY,
                save_to_db=True
            )
            stats["vnexpress"] = len(vnexpress_articles)
            
            # Update status
            stats["status"] = "completed"
            stats["total"] = stats["dantri"] + stats["vnexpress"]
            
            # Update system status in database
            self.update_system_status("last_crawl", datetime.now().isoformat())
            
            logger.info(f"✅ Crawling completed: {stats['total']} articles")
            
        except Exception as e:
            stats["status"] = "failed"
            stats["errors"].append(str(e))
            logger.error(f"❌ Crawling failed: {e}")
        
        finally:
            stats["end_time"] = datetime.now().isoformat()
            stats["duration"] = (datetime.now() - start_time).total_seconds()
            self.task_history.append(stats)
        
        return stats
    
    def summarize_news(self) -> Dict:
        """Thực hiện tóm tắt tin tức"""
        logger.info("🔄 Starting news summarization task...")
        start_time = datetime.now()
        stats = {
            "task": "summarize",
            "start_time": start_time.isoformat(),
            "status": "running",
            "processed": 0,
            "successful": 0,
            "failed": 0,
            "errors": []
        }
        
        try:
            # Initialize summarizer if needed
            if not self.summarizer:
                self.initialize_services()
            
            # Run summarization
            logger.info("📝 Summarizing articles...")
            result = self.summarizer.batch_summarize(
                batch_size=self.config.SUMMARIZE_BATCH_SIZE,
                max_articles=None  # Process all unsummarized
            )
            
            # Update stats
            stats.update({
                "status": "completed",
                "processed": result["processed"],
                "successful": result["successful"],
                "failed": result["failed"]
            })
            
            # Update system status
            self.update_system_status("last_summarization", datetime.now().isoformat())
            
            logger.info(f"✅ Summarization completed: {stats['successful']} articles")
            
        except Exception as e:
            stats["status"] = "failed"
            stats["errors"].append(str(e))
            logger.error(f"❌ Summarization failed: {e}")
        
        finally:
            stats["end_time"] = datetime.now().isoformat()
            stats["duration"] = (datetime.now() - start_time).total_seconds()
            self.task_history.append(stats)
        
        return stats
    
    def cleanup_old_data(self) -> int:
        """Dọn dẹp dữ liệu cũ"""
        logger.info("🧹 Starting cleanup task...")
        
        try:
            # Cleanup old articles
            deleted_count = self.crawler.cleanup_old_articles(
                days=self.config.CLEANUP_OLD_ARTICLES_DAYS
            )
            
            # Update system status
            self.update_system_status("last_cleanup", datetime.now().isoformat())
            
            logger.info(f"✅ Cleanup completed: {deleted_count} articles removed")
            return deleted_count
            
        except Exception as e:
            logger.error(f"❌ Cleanup failed: {e}")
            return 0
    
    def update_system_status(self, field: str, value):
        """Cập nhật trạng thái hệ thống trong database"""
        try:
            self.db['system_status'].update_one(
                {"_id": "system_status"},
                {
                    "$set": {
                        field: value,
                        "last_update": datetime.now().isoformat()
                    },
                    "$inc": {"update_count": 1}
                },
                upsert=True
            )
        except Exception as e:
            logger.error(f"Failed to update system status: {e}")
    
    def get_task_summary(self) -> Dict:
        """Lấy tóm tắt các task đã chạy"""
        summary = {
            "total_tasks": len(self.task_history),
            "crawl_tasks": 0,
            "summarize_tasks": 0,
            "successful": 0,
            "failed": 0,
            "last_5_tasks": []
        }
        
        for task in self.task_history:
            if task["task"] == "crawl":
                summary["crawl_tasks"] += 1
            else:
                summary["summarize_tasks"] += 1
            
            if task["status"] == "completed":
                summary["successful"] += 1
            else:
                summary["failed"] += 1
        
        # Get last 5 tasks
        summary["last_5_tasks"] = self.task_history[-5:] if self.task_history else []
        
        return summary
    
    def close(self):
        """Đóng kết nối"""
        if self.crawler:
            self.crawler.close_db_connection()
        if self.summarizer:
            self.summarizer.close_connection()
        if self.db_client:
            self.db_client.close()
        logger.info("🔒 All connections closed")

# ========================= SCHEDULER =========================

class NewsScheduler:
    """Scheduler chính để điều phối các task"""
    
    def __init__(self, config: SchedulerConfig):
        self.config = config
        self.task_manager = NewsTaskManager(config)
        self.running = False
        self.threads = []
        
    def setup_schedules(self):
        """Thiết lập lịch chạy cho các task"""
        
        # Schedule crawling
        schedule.every(self.config.CRAWL_INTERVAL_MINUTES).minutes.do(
            self.run_threaded, self.task_manager.crawl_news
        )
        logger.info(f"📅 Scheduled crawling every {self.config.CRAWL_INTERVAL_MINUTES} minutes")
        
        # Schedule summarization (chạy sau crawling 5 phút)
        schedule.every(self.config.SUMMARIZE_INTERVAL_MINUTES).minutes.do(
            self.run_threaded, self.task_manager.summarize_news
        )
        logger.info(f"📅 Scheduled summarization every {self.config.SUMMARIZE_INTERVAL_MINUTES} minutes")
        
        # Schedule cleanup (daily)
        schedule.every(self.config.CLEANUP_INTERVAL_HOURS).hours.do(
            self.run_threaded, self.task_manager.cleanup_old_data
        )
        logger.info(f"📅 Scheduled cleanup every {self.config.CLEANUP_INTERVAL_HOURS} hours")
        
        # Run initial tasks
        logger.info("🚀 Running initial tasks...")
        self.run_initial_tasks()
    
    def run_threaded(self, job_func):
        """Chạy task trong thread riêng"""
        job_thread = threading.Thread(target=job_func)
        job_thread.daemon = True
        job_thread.start()
        self.threads.append(job_thread)
    
    def run_initial_tasks(self):
        """Chạy task ban đầu khi khởi động"""
        # Crawl first
        self.task_manager.crawl_news()
        
        # Wait a bit then summarize
        time.sleep(10)
        self.task_manager.summarize_news()
    
    def start(self):
        """Bắt đầu scheduler"""
        self.running = True
        logger.info("🚀 News Scheduler started")
        logger.info(f"⏰ Crawl interval: {self.config.CRAWL_INTERVAL_MINUTES} minutes")
        logger.info(f"⏰ Summarize interval: {self.config.SUMMARIZE_INTERVAL_MINUTES} minutes")
        
        # Setup schedules
        self.setup_schedules()
        
        # Main loop
        while self.running:
            try:
                schedule.run_pending()
                time.sleep(1)
                
                # Log status every hour
                if datetime.now().minute == 0 and datetime.now().second < 2:
                    self.log_status()
                    
            except KeyboardInterrupt:
                logger.info("⚠️ Scheduler interrupted by user")
                self.stop()
                break
            except Exception as e:
                logger.error(f"Error in scheduler loop: {e}")
                time.sleep(60)  # Wait before retrying
    
    def stop(self):
        """Dừng scheduler"""
        self.running = False
        
        # Wait for threads to complete
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=10)
        
        # Close connections
        self.task_manager.close()
        logger.info("👋 Scheduler stopped")
    
    def log_status(self):
        """Log trạng thái hiện tại"""
        summary = self.task_manager.get_task_summary()
        logger.info(f"📊 Status - Tasks: {summary['total_tasks']}, "
                   f"Success: {summary['successful']}, "
                   f"Failed: {summary['failed']}")
    
    def run_once(self):
        """Chạy một lần duy nhất (không lặp)"""
        logger.info("🔄 Running one-time execution...")
        
        # Crawl
        crawl_stats = self.task_manager.crawl_news()
        logger.info(f"Crawl results: {crawl_stats['total']} articles")
        
        # Wait a bit
        time.sleep(5)
        
        # Summarize
        summarize_stats = self.task_manager.summarize_news()
        logger.info(f"Summarize results: {summarize_stats['successful']} articles")
        
        # Close
        self.task_manager.close()
        logger.info("✅ One-time execution completed")

# ========================= PROCESS MANAGER =========================

class ProcessManager:
    """Quản lý process với systemd hoặc supervisor"""
    
    @staticmethod
    def create_systemd_service():
        """Tạo file systemd service"""
        service_content = """[Unit]
Description=Vietnamese News Scheduler
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/path/to/your/project
Environment="PYTHONPATH=/path/to/your/project"
ExecStart=/usr/bin/python3 /path/to/your/project/news_scheduler.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
"""
        
        print("Systemd service file content:")
        print(service_content)
        print("\nSave this to: /etc/systemd/system/news-scheduler.service")
        print("Then run:")
        print("  sudo systemctl daemon-reload")
        print("  sudo systemctl enable news-scheduler")
        print("  sudo systemctl start news-scheduler")
    
    @staticmethod
    def create_supervisor_config():
        """Tạo file supervisor config"""
        config_content = """[program:news_scheduler]
command=/usr/bin/python3 /path/to/your/project/news_scheduler.py
directory=/path/to/your/project
user=ubuntu
autostart=true
autorestart=true
redirect_stderr=true
stdout_logfile=/var/log/news_scheduler.log
environment=PYTHONPATH="/path/to/your/project"
"""
        
        print("Supervisor config content:")
        print(config_content)
        print("\nSave this to: /etc/supervisor/conf.d/news_scheduler.conf")
        print("Then run:")
        print("  sudo supervisorctl reread")
        print("  sudo supervisorctl update")
        print("  sudo supervisorctl start news_scheduler")

# ========================= MAIN =========================

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='News Scheduler - Automated crawling and summarization')
    parser.add_argument('--mode', choices=['continuous', 'once', 'service-config'],
                       default='continuous',
                       help='Running mode: continuous (default), once, or service-config')
    parser.add_argument('--crawl-interval', type=int, default=30,
                       help='Crawl interval in minutes (default: 30)')
    parser.add_argument('--summarize-interval', type=int, default=35,
                       help='Summarize interval in minutes (default: 35)')
    parser.add_argument('--use-ai', action='store_true',
                       help='Use AI model for summarization')
    
    args = parser.parse_args()
    
    # Handle service config mode
    if args.mode == 'service-config':
        print("="*60)
        print("SERVICE CONFIGURATION")
        print("="*60)
        ProcessManager.create_systemd_service()
        print("\n" + "="*60 + "\n")
        ProcessManager.create_supervisor_config()
        return
    
    # Configure from arguments
    config = SchedulerConfig()
    config.CRAWL_INTERVAL_MINUTES = args.crawl_interval
    config.SUMMARIZE_INTERVAL_MINUTES = args.summarize_interval
    config.USE_AI_MODEL = args.use_ai
    
    # Print configuration
    print("="*60)
    print("NEWS SCHEDULER CONFIGURATION")
    print("="*60)
    print(f"Mode: {args.mode}")
    print(f"Crawl interval: {config.CRAWL_INTERVAL_MINUTES} minutes")
    print(f"Summarize interval: {config.SUMMARIZE_INTERVAL_MINUTES} minutes")
    print(f"Use AI model: {config.USE_AI_MODEL}")
    print(f"Database: {config.DATABASE_NAME}")
    print("="*60)
    
    # Create and run scheduler
    scheduler = NewsScheduler(config)
    
    # Signal handler for graceful shutdown
    def signal_handler(sig, frame):
        logger.info("\n⚠️ Received interrupt signal")
        scheduler.stop()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        if args.mode == 'once':
            scheduler.run_once()
        else:
            scheduler.start()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        scheduler.stop()
        sys.exit(1)

if __name__ == "__main__":
    main()