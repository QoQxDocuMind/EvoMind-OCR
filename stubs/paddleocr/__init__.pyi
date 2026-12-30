"""Typed boundary for the optional isolated PaddleOCR-VL service."""

class PaddleResult:
    @property
    def json(self) -> dict[str, object]: ...

class PaddleOCRVL:
    def __init__(
        self,
        *,
        pipeline_version: str,
        device: str,
        layout_detection_model_name: str,
        vl_rec_model_name: str,
        vl_rec_backend: str,
        vl_rec_server_url: str,
        vl_rec_api_model_name: str,
        vl_rec_max_concurrency: int,
        layout_threshold: float,
        layout_nms: bool,
        layout_deform_conf_thresh: float,
        layout_deform_min_roll: float,
        layout_deform_min_shear: float,
        layout_deform_min_keystone: float,
        use_chart_recognition: bool,
        use_seal_recognition: bool,
        format_block_content: bool,
        use_doc_orientation_classify: bool,
        use_doc_unwarping: bool,
        use_layout_detection: bool,
        use_layout_deform: bool,
        merge_layout_blocks: bool,
        cpu_threads: int,
        use_ocr_for_image_block: bool,
    ) -> None: ...
    def predict(
        self,
        input: str,
        *,
        layout_threshold: float,
        layout_nms: bool,
        layout_deform_conf_thresh: float,
        layout_deform_min_roll: float,
        layout_deform_min_shear: float,
        layout_deform_min_keystone: float,
        use_layout_detection: bool,
        use_doc_orientation_classify: bool,
        use_doc_unwarping: bool,
        use_layout_deform: bool,
        merge_layout_blocks: bool,
        use_chart_recognition: bool,
        use_seal_recognition: bool,
        use_ocr_for_image_block: bool,
        format_block_content: bool,
        min_pixels: int,
        max_pixels: int,
        temperature: float,
        max_new_tokens: int,
    ) -> list[PaddleResult]: ...
