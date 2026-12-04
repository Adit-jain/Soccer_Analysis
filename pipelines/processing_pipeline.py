import sys
from pathlib import Path
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_DIR))

import cv2
import pandas as pd
from utils import read_video, write_video


class ProcessingPipeline:
    """
    Pipeline for video processing utilities like reading, writing, and ball interpolation.
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def read_video_frames(video_path, frame_count=-1):
        """
        Read video frames from a file.
        
        Args:
            video_path: Path to the video file
            frame_count: Number of frames to read (-1 for all frames)
            
        Returns:
            List of video frames
        """
        print(f"Reading video from {video_path}...")
        return read_video(video_path, frame_count=frame_count)

    @staticmethod
    def get_video_fps(video_path, default_fps=30):
        """
        Get the frame rate of a video file.

        Args:
            video_path: Path to the video file
            default_fps: Value returned if the frame rate cannot be read

        Returns:
            Frames per second of the video
        """
        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps if fps and fps > 0 else default_fps

    @staticmethod
    def write_video_output(frames, output_path, fps=30):
        """
        Write video frames to an output file.
        
        Args:
            frames: List of video frames to write
            output_path: Output video file path
            fps: Frames per second for output video
        """
        print(f"Writing video to {output_path}...")
        write_video(frames, output_path, fps=fps)
    
    @staticmethod
    def interpolate_ball_tracks(tracks):
        """
        Interpolate ball tracks to fill in missing detections.
        
        Args:
            tracks: Dictionary containing tracking data
            
        Returns:
            Updated tracks with interpolated ball positions
        """
        # Get ball tracks
        ball_tracks = tracks['ball']
        if len(ball_tracks) == 0:
            return tracks

        # Convert to DataFrame for interpolation (None -> NaN so columns are numeric)
        df = pd.DataFrame.from_dict(ball_tracks, orient='index', columns=['x1', 'y1', 'x2', 'y2'])
        df = df.astype(float)

        # Perform linear interpolation
        df = df.interpolate(method='linear', limit_direction='both', limit=30)

        # Convert back to dictionary format, keeping the original frame indices
        new_tracks = {index: box for index, box in zip(df.index, df.to_numpy())}
        
        # Update original tracks
        tracks['ball'] = new_tracks
        return tracks
    
    @staticmethod
    def generate_output_path(input_path, suffix="_tracked"):
        """
        Generate an .mp4 output path next to the input video with a suffix.

        Works for any input extension (.mp4, .mov, .avi, ...), so the output
        never overwrites the input video.

        Args:
            input_path: Original video path
            suffix: Suffix to add before file extension

        Returns:
            Generated output path
        """
        input_path = Path(input_path)
        return str(input_path.with_name(f"{input_path.stem}{suffix}.mp4"))