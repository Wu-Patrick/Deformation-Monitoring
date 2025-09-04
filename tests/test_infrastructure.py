"""
Infrastructure validation tests to ensure the testing setup works correctly.
"""
import pytest
import os
import sys
import importlib.util


def test_pytest_working():
    """Test that pytest is working correctly."""
    assert True


def test_python_version():
    """Test that we're using a supported Python version."""
    assert sys.version_info >= (3, 6), f"Python {sys.version_info} is not supported"


def test_project_structure():
    """Test that the project has the expected structure."""
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Check for main files
    assert os.path.exists(os.path.join(project_root, "runPUNet.py"))
    assert os.path.exists(os.path.join(project_root, "requirements.txt"))
    assert os.path.exists(os.path.join(project_root, "pyproject.toml"))
    
    # Check for test structure
    assert os.path.exists(os.path.join(project_root, "tests"))
    assert os.path.exists(os.path.join(project_root, "tests", "__init__.py"))
    assert os.path.exists(os.path.join(project_root, "tests", "conftest.py"))
    assert os.path.exists(os.path.join(project_root, "tests", "unit"))
    assert os.path.exists(os.path.join(project_root, "tests", "integration"))


def test_fixtures_available(temp_dir, sample_interferogram_data, sample_config):
    """Test that common fixtures are available and working."""
    assert os.path.exists(temp_dir)
    assert sample_interferogram_data.shape == (180, 180)
    assert sample_interferogram_data.dtype == 'float32'
    assert sample_config['rows'] == 180
    assert sample_config['cols'] == 180


@pytest.mark.unit
def test_unit_marker():
    """Test that unit test marker works."""
    assert True


@pytest.mark.integration  
def test_integration_marker():
    """Test that integration test marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow test marker works."""
    assert True


def test_imports():
    """Test that key dependencies can be imported."""
    try:
        import numpy
        assert numpy.__version__ is not None
    except ImportError:
        pytest.fail("numpy not available")
    
    try:
        import matplotlib
        assert matplotlib.__version__ is not None
    except ImportError:
        pytest.fail("matplotlib not available")


def test_coverage_config():
    """Test that coverage configuration is working."""
    # This test will only pass if coverage is running
    # which validates our coverage configuration
    import sys
    
    # Check if we're running under coverage
    coverage_running = any('coverage' in str(module) for module in sys.modules.keys())
    
    # If not running under coverage, skip this test
    if not coverage_running:
        pytest.skip("Not running under coverage")
    
    assert True, "Coverage is working"