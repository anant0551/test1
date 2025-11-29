import yt_dlp
import time

def get_stream_url(youtube_url):
    """
    Extracts the direct .m3u8 stream URL from a YouTube Live link.
    Retries up to 3 times if connection fails.
    """
    options = {
        'format': 'best[height<=720]',  # Limit to 720p to save CPU
        'quiet': True,
        'no_warnings': True,
    }
    
    for _ in range(3):
        try:
            with yt_dlp.YoutubeDL(options) as ydl:
                info = ydl.extract_info(youtube_url, download=False)
                return info['url']
        except Exception as e:
            print(f"Error extracting stream: {e}. Retrying...")
            time.sleep(2)
    return None