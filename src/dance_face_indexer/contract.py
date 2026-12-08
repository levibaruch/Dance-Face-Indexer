"""Values this indexer shares with the Dance-Face server.

The indexer and the server write to the same database and compare the same
face embeddings. Each value below has a counterpart on the server. Changing one
here without changing it there breaks matching or corrupts stored rows, so
these are constants rather than settings.
"""

# Face model. A selfie (embedded by the server) and a photo (embedded here)
# only compare when both use the same model at the same detection size.
FACE_MODEL_NAME = "antelopev2"
FACE_DETECTION_SIZE_PX = 640

# photos.indexed: the hand-over between indexer and server.
PHOTO_PENDING = 0  # registered, faces not detected yet
PHOTO_INDEXED = 1  # faces detected and stored
PHOTO_ERROR = 2  # detection failed, reason in photos.index_error

# Files with any other extension are not photos.
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"})

# photos.photographer when the metadata names nobody. NULL means "not read yet".
UNKNOWN_PHOTOGRAPHER = "Unknown"
