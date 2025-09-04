import pytest
import tempfile
import os
import numpy as np
from unittest.mock import Mock, patch


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def sample_interferogram_data():
    """Generate sample interferogram data for testing."""
    rows, cols = 180, 180
    # Create synthetic interferogram data with phase information
    x = np.linspace(-np.pi, np.pi, cols)
    y = np.linspace(-np.pi, np.pi, rows)
    X, Y = np.meshgrid(x, y)
    
    # Synthetic phase data with some pattern
    phase_data = np.sin(2 * X) * np.cos(2 * Y) + 0.1 * np.random.randn(rows, cols)
    
    return phase_data.astype(np.float32)


@pytest.fixture
def sample_wzp_file(temp_dir, sample_interferogram_data):
    """Create a sample .wzp file for testing."""
    file_path = os.path.join(temp_dir, "test_interferogram.wzp")
    sample_interferogram_data.tofile(file_path)
    return file_path


@pytest.fixture
def sample_tif_file(temp_dir, sample_interferogram_data):
    """Create a sample .tif file for testing."""
    try:
        import tifffile
        file_path = os.path.join(temp_dir, "test_interferogram.tif")
        tifffile.imwrite(file_path, sample_interferogram_data)
        return file_path
    except ImportError:
        pytest.skip("tifffile not available")


@pytest.fixture
def mock_tensorflow_session():
    """Mock TensorFlow session for testing."""
    with patch('tensorflow.Session') as mock_session:
        session_instance = Mock()
        mock_session.return_value = session_instance
        yield session_instance


@pytest.fixture
def mock_checkpoint_dir(temp_dir):
    """Create a mock checkpoint directory with required files."""
    checkpoint_dir = os.path.join(temp_dir, "checkpoint")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Create minimal checkpoint files
    checkpoint_file = os.path.join(checkpoint_dir, "checkpoint")
    with open(checkpoint_file, "w") as f:
        f.write('model_checkpoint_path: "PUNet-tensorflow-ZhipengWu"\n')
        f.write('all_model_checkpoint_paths: "PUNet-tensorflow-ZhipengWu"\n')
    
    return checkpoint_dir


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        'rows': 180,
        'cols': 180,
        'input_channels': 1,
        'output_channels': 1,
        'batch_size': 1
    }


@pytest.fixture
def mock_args():
    """Mock command line arguments."""
    args = Mock()
    args.input = "data/test/interf"
    args.output = "data/test/unwrapped"
    args.outputPng = 1
    args.rows = 180
    args.cols = 180
    args.ckpt_dir = "./checkpoint"
    return args


@pytest.fixture(autouse=True)
def suppress_tensorflow_warnings():
    """Suppress TensorFlow warnings during testing."""
    import warnings
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    warnings.filterwarnings('ignore', category=FutureWarning)
    
    # Mock TensorFlow to avoid actual GPU operations during testing
    with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '-1'}):
        yield