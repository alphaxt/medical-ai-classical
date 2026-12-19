"""
Week 2: Advanced Python Decorators for Medical AI
Timing, logging, caching, and validation decorators.
"""

import time
import functools
from typing import Callable, Any
from datetime import datetime


def timer_decorator(func: Callable) -> Callable:
    """
    Decorator to measure execution time of a function.
    Useful for profiling diagnostic search algorithms.
    
    Usage:
        @timer_decorator
        def my_search_function():
            pass
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        elapsed = end_time - start_time
        print(f"⏱ {func.__name__} executed in {elapsed:.6f} seconds")
        return result
    return wrapper


def log_decorator(func: Callable) -> Callable:
    """
    Decorator to log function calls with timestamp and arguments.
    Useful for tracking diagnostic steps.
    
    Usage:
        @log_decorator
        def diagnose_patient(patient_id):
            pass
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] ▶ {func.__name__} called with args={args}, kwargs={kwargs}")
        try:
            result = func(*args, **kwargs)
            print(f"[{timestamp}] ✓ {func.__name__} returned: {result}")
            return result
        except Exception as e:
            print(f"[{timestamp}] ✗ {func.__name__} raised {type(e).__name__}: {e}")
            raise
    return wrapper


def memoize_decorator(func: Callable) -> Callable:
    """
    Decorator to cache function results.
    Useful for caching diagnostic predictions on repeated symptoms.
    
    Usage:
        @memoize_decorator
        def expensive_diagnosis(symptom_set):
            pass
    """
    cache = {}
    
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # Create hashable key from args and kwargs
        key = (args, tuple(sorted(kwargs.items())))
        
        if key not in cache:
            cache[key] = func(*args, **kwargs)
            print(f"💾 {func.__name__} computed and cached for key: {key}")
        else:
            print(f"⚡ {func.__name__} returned cached result for key: {key}")
        
        return cache[key]
    
    # Expose cache for introspection
    wrapper.cache = cache
    wrapper.clear_cache = lambda: cache.clear()
    
    return wrapper


def retry_decorator(max_retries: int = 3, delay: float = 1.0) -> Callable:
    """
    Decorator to retry a function on failure.
    Useful for robust database queries or external API calls.
    
    Args:
        max_retries: Number of retry attempts
        delay: Delay between retries in seconds
    
    Usage:
        @retry_decorator(max_retries=3, delay=1.0)
        def query_lab_results(test_id):
            pass
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for attempt in range(1, max_retries + 1):
                try:
                    result = func(*args, **kwargs)
                    if attempt > 1:
                        print(f"✓ {func.__name__} succeeded on attempt {attempt}")
                    return result
                except Exception as e:
                    if attempt == max_retries:
                        print(f"✗ {func.__name__} failed after {max_retries} attempts")
                        raise
                    print(f"⚠ {func.__name__} attempt {attempt} failed: {e}. Retrying in {delay}s...")
                    time.sleep(delay)
        return wrapper
    return decorator


def validate_input(validation_func: Callable) -> Callable:
    """
    Decorator to validate function inputs before execution.
    
    Args:
        validation_func: Function that takes *args, **kwargs and returns (is_valid, message)
    
    Usage:
        def validate_patient(patient):
            return patient.get('age', 0) > 0, "Age must be positive"
        
        @validate_input(validate_patient)
        def treat_patient(patient):
            pass
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            is_valid, message = validation_func(*args, **kwargs)
            if not is_valid:
                raise ValueError(f"Validation failed for {func.__name__}: {message}")
            return func(*args, **kwargs)
        return wrapper
    return decorator


def track_calls(func: Callable) -> Callable:
    """
    Decorator to track the number of times a function is called.
    Useful for understanding diagnostic algorithm complexity.
    
    Usage:
        @track_calls
        def search_algorithm(state):
            pass
        
        # Later:
        print(search_algorithm.call_count)
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        wrapper.call_count += 1
        wrapper.total_time += time.perf_counter()
        
        result = func(*args, **kwargs)
        
        wrapper.total_time = time.perf_counter() - wrapper.total_time
        return result
    
    wrapper.call_count = 0
    wrapper.total_time = 0.0
    
    return wrapper


def silent_fail(default_value: Any = None) -> Callable:
    """
    Decorator to silently catch exceptions and return a default value.
    Use carefully in production—only for non-critical operations.
    
    Usage:
        @silent_fail(default_value=[])
        def get_related_diagnoses(disease):
            # May fail
            pass
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                return func(*args, **kwargs)
            except Exception as e:
                print(f"⚠ {func.__name__} silently failed: {type(e).__name__}: {e}")
                return default_value
        return wrapper
    return decorator


if __name__ == "__main__":
    # Demo decorators
    
    @timer_decorator
    @log_decorator
    def sample_diagnosis():
        """Sample function to demonstrate decorators."""
        time.sleep(0.1)
        return "Flu suspected"
    
    result = sample_diagnosis()
    print(f"Result: {result}\n")
    
    @memoize_decorator
    def expensive_lab_analysis(symptom_code):
        """Simulate expensive computation."""
        time.sleep(0.2)
        return f"Analysis for symptom {symptom_code}"
    
    print(expensive_lab_analysis("S001"))
    print(expensive_lab_analysis("S001"))  # Should use cache
