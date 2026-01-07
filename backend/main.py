"""
Document Vectorization Module
Vectorizes .txt files and stores them in Vectorized Database
"""
from Vectorizer import DocumentVectorizer
import os
from datetime import datetime

# Usage
if __name__ == "__main__":

    # Initialize vectorizer
    vectorizer = DocumentVectorizer(chunk_size=400, overlap=70)
    
    # 1. Scan Documents folder for all .txt files
    documents_folder = "Documents"

    if not os.path.exists(documents_folder):
        print(f"Creating '{documents_folder}' folder...")
        os.makedirs(documents_folder)
        print(f"Please add .txt files to the '{documents_folder}' folder and run again.")
    
    else:
        # Get all .txt files from Documents folder
        txt_files = [
            os.path.join(documents_folder, f) 
            for f in os.listdir(documents_folder) 
            if f.endswith('.txt')
        ]
        
        if txt_files:
            print(f"Found {len(txt_files)} .txt files in '{documents_folder}'")
            vectorizer.vectorize_multiple_files(txt_files)
        else:
            print(f"No .txt files found in '{documents_folder}' folder")

    # # 2. Process YouTube comments
    # youtube_folder = os.path.join("Google Takeout", "Youtube")
    
    # if os.path.exists(youtube_folder):
    #     vectorizer.vectorize_youtube_folder(youtube_folder)
    # else:
    #     print(f"\n⏭️  YouTube folder not found: {youtube_folder}")
    #     print("   (This is optional - will process if available)")
    
    # Show database info
    vectorizer.get_database_info()