"""
Document Vectorization Module
Vectorizes .txt files and stores them in Vectorized Database
"""
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import pickle
from datetime import datetime
import json
import hashlib
import csv
import re
from bs4 import BeautifulSoup

class DocumentVectorizer:
    def __init__(self, db_folder="Vectorized Database", chunk_size=300, overlap=50):
        self.db_folder = db_folder
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.model = SentenceTransformer('BAAI/bge-m3')
        
        os.makedirs(self.db_folder, exist_ok=True)
        
        self.db_path = os.path.join(self.db_folder, "vector_db.pkl")
        self.metadata_path = os.path.join(self.db_folder, "file_metadata.json")
        self.database = self._load_database()
        self.file_metadata = self._load_file_metadata() 

    def _load_database(self):
        """Load existing database or create new one"""
        if os.path.exists(self.db_path):
            with open(self.db_path, 'rb') as f:
                return pickle.load(f)
        return {"documents": [], "chunks": [], "embeddings": [], "metadata": []}
    
    def _load_file_metadata(self):
        """Load file processing metadata (tracks which files have been processed)"""
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_file_metadata(self):
        """Save file metadata to disk"""
        with open(self.metadata_path, 'w') as f:
            json.dump(self.file_metadata, f, indent=2)
        
    def _get_file_hash(self, filename):
        """Calculate hash of file content"""
        with open(filename, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
        
    def _should_process_file(self, filename):
        """Check if file needs to be processed (new or modified)"""
        if filename not in self.file_metadata:
            return True, "New file"
        
        current_hash = self._get_file_hash(filename)
        stored_hash = self.file_metadata[filename].get("hash")
        
        if current_hash != stored_hash:
            return True, "File modified"
        
        return False, "Already processed"
    
    def _remove_old_chunks(self, filename):
        """Remove old chunks of a file from database"""
        indices_to_remove = [i for i, doc in enumerate(self.database["documents"]) if doc == filename]
        
        for index in sorted(indices_to_remove, reverse=True):
            del self.database["documents"][index]
            del self.database["chunks"][index]
            del self.database["embeddings"][index]
            del self.database["metadata"][index]
        
        if indices_to_remove:
            print(f"   Removed {len(indices_to_remove)} old chunks")
    
    def _save_database(self):
        """Save database to disk"""
        with open(self.db_path, 'wb') as f:
            pickle.dump(self.database, f)
        print(f"✓ Database saved to {self.db_path}")
    
    def chunk_text(self, text):
        """Split text into overlapping chunks"""
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += self.chunk_size - self.overlap
            if end >= text_length:
                break
        
        return chunks
    
    def _parse_youtube_comment_json(self, comment_json_str):
        """Parse YouTube comment JSON structure to extract text"""
        try:
            # Extract all text from JSON-like structure
            # Pattern: {"text":"content"} or {"text":"content","link":...}
            text_parts = re.findall(r'"text":"([^"]*)"', comment_json_str)
            return ' '.join(text_parts).strip()
        except:
            return comment_json_str  # Return as-is if parsing fails
        
    def _extract_video_id_from_url(self, url):
        """Extract video ID from YouTube URL"""
        patterns = [
            r'watch\?v=([a-zA-Z0-9_-]{11})',
            r'youtu\.be/([a-zA-Z0-9_-]{11})',
            r'/embed/([a-zA-Z0-9_-]{11})'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None
    
    def _create_youtube_comment_chunk(self, comment_text, video_id, timestamp):
        """Create RAG-friendly chunk for YouTube comment"""
        return f"""YouTube Video I commented on: {video_id}
    Video URL: https://www.youtube.com/watch?v={video_id}
    Date: {timestamp}

    My Comment:
    {comment_text}"""

    def _create_youtube_watch_chunk(self, video_title, video_url, video_id, watch_time, channel_name=None, channel_url=None):
        """Create RAG-friendly chunk for YouTube watch history"""
        chunk = f"""YouTube Video I watched: {video_title}
    Video ID: {video_id}
    Video URL: {video_url}
    Watched on: {watch_time}"""
        
        # Add channel info if available
        if channel_name:
            chunk += f"\nChannel: {channel_name}"
        if channel_url:
            chunk += f"\nChannel URL: {channel_url}"
        
        chunk += "\n\nContext: This is a video from my YouTube watch history."
        
        return chunk
    
    def vectorize_youtube_comments(self, csv_file):
        """Vectorize YouTube comments CSV file"""
        if not self._should_process(csv_file):
            return False
        
        print(f"\n📹 Processing YouTube Comments: {csv_file}")
        
        comments_processed = 0
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                comment_text = self._parse_youtube_comment_json(row.get('Comment text', ''))
                
                if not comment_text or len(comment_text) < 10:
                    continue
                
                video_id = row.get('Video ID', 'Unknown')
                timestamp = row.get('Comment create timestamp', '')[:10]
                
                # Create chunk and embedding
                chunk = self._create_youtube_comment_chunk(comment_text, video_id, timestamp)
                self._add_chunk_to_database(
                    chunk=chunk,
                    filename=csv_file,
                    metadata={
                        "source_type": "youtube_comment",
                        "video_id": video_id,
                        "video_url": f"https://www.youtube.com/watch?v={video_id}",
                        "comment_date": timestamp
                    }
                )
                
                comments_processed += 1
        
        self._finalize_processing(csv_file, comments_processed, "youtube_comments")
        return True
    
    def vectorize_youtube_watch_history(self, html_file):
        """Vectorize YouTube watch history HTML file (optimized with batch encoding)"""
        if not self._should_process(html_file):
            return False
        
        print(f"\n📺 Processing YouTube Watch History: {html_file}")
        print("   Parsing HTML...")
        
        with open(html_file, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
        
        # Find all main video cards (correct structure)
        video_cards = soup.find_all('div', class_='content-cell mdl-cell mdl-cell--6-col mdl-typography--body-1')
        
        print(f"   Found {len(video_cards)} videos in watch history")
        
        if len(video_cards) == 0:
            print("   ⚠️ No videos found. Check HTML structure.")
            return False
        
        # Collect all video data first (before encoding)
        videos_data = []
        
        for idx, card in enumerate(video_cards, 1):
            # Find all <a> tags in this card
            links = card.find_all('a')
            
            if len(links) < 2:
                continue
            
            # First <a> tag: video link and title
            video_link = links[0]
            video_url = video_link.get('href', '')
            video_title = video_link.get_text(strip=True)
            
            # Second <a> tag: channel name and link
            channel_link = links[1]
            channel_name = channel_link.get_text(strip=True)
            channel_url = channel_link.get('href', '')
            
            # Extract video ID
            video_id = self._extract_video_id_from_url(video_url)
            if not video_id:
                continue
            
            # Extract datetime (plain text after the <a> tags)
            text_content = card.get_text()
            date_match = re.search(r'(\d{1,2}\s+\w+\s+\d{4},\s+\d{2}:\d{2}:\d{2})', text_content)
            watch_time = date_match.group(1) if date_match else "Unknown"
            
            # Skip if title is too short
            # if len(video_title) < 5:
            #     continue
            
            videos_data.append({
                'title': video_title,
                'url': video_url,
                'video_id': video_id,
                'watch_time': watch_time,
                'channel_name': channel_name,
                'channel_url': channel_url
            })
            
            # Show progress every 100 videos
            if idx % 100 == 0:
                print(f"   📊 Parsed {idx}/{len(video_cards)} videos...")
        
        print(f"   ✓ Parsed {len(videos_data)} valid videos")
        
        # Create all chunks at once
        print("   Creating chunks...")
        chunks = []
        for video in videos_data:
            chunk = self._create_youtube_watch_chunk(
                video['title'],
                video['url'],
                video['video_id'],
                video['watch_time'],
                video['channel_name'],
                video['channel_url']
            )
            chunks.append(chunk)
        
        # BATCH ENCODE (huge speedup!)
        print(f"   🚀 Encoding {len(chunks)} chunks in batch (this is much faster)...")
        embeddings = self.model.encode(chunks, show_progress_bar=True, batch_size=32)
        
        # Add all to database
        print("   💾 Adding to database...")
        for idx, (video, chunk, embedding) in enumerate(zip(videos_data, chunks, embeddings), 1):
            self.database["documents"].append(html_file)
            self.database["chunks"].append(chunk)
            self.database["embeddings"].append(embedding)
            
            self.database["metadata"].append({
                "filename": html_file,
                "timestamp": datetime.now().isoformat(),
                "source_type": "youtube_watch_history",
                "video_id": video['video_id'],
                "video_url": video['url'],
                "video_title": video['title'],
                "watch_time": video['watch_time'],
                "channel_name": video['channel_name'],
                "channel_url": video['channel_url']
            })
            
            # Show progress with video title
            if idx % 100 == 0 or idx == len(videos_data):
                print(f"   📹 [{idx}/{len(videos_data)}] {video['title'][:50]}... ({video['channel_name']})")
        
        self._finalize_processing(html_file, len(videos_data), "youtube_watch_history")
        return True

    def vectorize_youtube_folder(self, youtube_folder):
        """Vectorize all YouTube data (comments + watch history)"""
        
        # Process comments
        comments_folder = os.path.join(youtube_folder, "comments")
        if os.path.exists(comments_folder):
            csv_files = [
                os.path.join(comments_folder, f)
                for f in os.listdir(comments_folder)
                if f.endswith('.csv')
            ]
            
            if csv_files:
                print(f"\n📹 Found {len(csv_files)} YouTube comment files")
                for csv_file in csv_files:
                    self.vectorize_youtube_comments(csv_file)
        
        # Process watch history
        history_folder = os.path.join(youtube_folder, "history")
        if os.path.exists(history_folder):
            html_files = [
                os.path.join(history_folder, f)
                for f in os.listdir(history_folder)
                if f.endswith('.html') and 'watch-history' in f.lower()
            ]
            
            if html_files:
                print(f"\n📺 Found {len(html_files)} YouTube watch history files")
                for html_file in html_files:
                    self.vectorize_youtube_watch_history(html_file)

    
    # ============================================================================
    # HELPER METHODS (Make code more modular)
    # ============================================================================

    def _should_process(self, filename):
        """Check if file needs processing and handle old chunks removal"""
        if not os.path.exists(filename):
            print(f"✗ File not found: {filename}")
            return False
        
        should_process, reason = self._should_process_file(filename)
        
        if not should_process:
            print(f"\n⏭️  Skipping: {filename} ({reason})")
            return False
        
        # Remove old chunks if file was modified
        if reason == "File modified":
            self._remove_old_chunks(filename)
        
        return True

    def _add_chunk_to_database(self, chunk, filename, metadata):
        """Add a single chunk with embedding to database"""
        embedding = self.model.encode(chunk)
        
        self.database["documents"].append(filename)
        self.database["chunks"].append(chunk)
        self.database["embeddings"].append(embedding)
        
        # Merge metadata with standard fields
        full_metadata = {
            "filename": filename,
            "timestamp": datetime.now().isoformat(),
            **metadata
        }
        self.database["metadata"].append(full_metadata)

    def _finalize_processing(self, filename, chunks_count, source_type):
        """Save database and metadata after processing"""
        print(f"   Processed {chunks_count} items")
        
        self.file_metadata[filename] = {
            "hash": self._get_file_hash(filename),
            "last_processed": datetime.now().isoformat(),
            "num_chunks": chunks_count,
            "source_type": source_type
        }
        
        self._save_database()
        self._save_file_metadata()
        print(f"✓ Added {chunks_count} chunks from {filename} to database")


    def vectorize_file(self, filename):
        """Vectorize a single .txt file and add to database"""
        if not self._should_process(filename):
            return False
        
        print(f"\n📄 Processing: {filename}")
        
        with open(filename, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"   Text length: {len(text)} characters")
        
        chunks = self.chunk_text(text)
        print(f"   Created {len(chunks)} chunks")
        
        for chunk in chunks:
            self._add_chunk_to_database(
                chunk=chunk,
                filename=filename,
                metadata={"chunk_size": self.chunk_size}
            )
        
        self._finalize_processing(filename, len(chunks), "text_document")
        return True
    
    def vectorize_multiple_files(self, filenames):
        """Vectorize multiple files"""
        for filename in filenames:
            self.vectorize_file(filename)
    
    def get_database_info(self):
        """Get information about the current database"""
        total_chunks = len(self.database["chunks"])
        unique_docs = len(set(self.database["documents"]))
        
        print("\n" + "="*60)
        print("VECTORIZED DATABASE INFO")
        print("="*60)
        print(f"Total chunks: {total_chunks}")
        print(f"Unique documents: {unique_docs}")
        print(f"Database location: {self.db_path}")
        
        if unique_docs > 0:
            print("\nDocuments in database:")
            for doc in set(self.database["documents"]):
                count = self.database["documents"].count(doc)
                print(f"  • {doc}: {count} chunks")