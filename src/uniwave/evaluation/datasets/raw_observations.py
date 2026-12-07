"""Shared evaluation input/visualization helper."""

def initial_rgb(dataset, episode, start):
    if hasattr(dataset,"initial_rgb"):
        return dataset.initial_rgb(episode,start)
    import torch
    from torchcodec.decoders import VideoDecoder
    from uniwave.data.robodojo.dataset import CAMERAS, compose_rgb_frames

    meta, views = dataset.episodes[episode], []
    for camera in CAMERAS:
        key = f"videos/observation.images.{camera}"
        path = dataset.root / dataset.info["video_path"].format(
            video_key=f"observation.images.{camera}", chunk_index=meta[key + "/chunk_index"],
            file_index=meta[key + "/file_index"])
        offset = meta[key + "/from_timestamp"] * dataset.info["fps"]
        if abs(offset - round(offset)) > 1e-4:
            raise ValueError("Video offset is not frame-aligned")
        decoder = VideoDecoder(str(path), num_ffmpeg_threads=1)
        views.append(decoder.get_frame_at(round(offset) + start).data.unsqueeze(0))
        del decoder
    return compose_rgb_frames(torch.stack(views))[:, 0].unsqueeze(0)
