from pathlib import Path

import cv2

def read_video(vid_path, frame_count=300):
    """This function reads a video file and yields each frame of the video"""

    frames = []
    cap = cv2.VideoCapture(vid_path)
    counter = 0
    while cap.isOpened():
        success, frame = cap.read()

        if success:
            frames.append(frame)
        else:
            break

        counter += 1
        if counter == frame_count:
            break

    cap.release()

    return frames


def write_video(frames, out_path, fps=30):
    """This function writes the frames to a video file"""

    if len(frames) == 0:
        raise ValueError(f"No frames to write to {out_path}")

    # cv2.VideoWriter silently writes nothing if the folder is missing
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    height, width, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not out.isOpened():
        raise IOError(f"Could not open video writer for {out_path}")

    for frame in frames:
        out.write(frame)

    out.release()


def show_image(image, title="Image"):
    """This function displays an image"""

    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()