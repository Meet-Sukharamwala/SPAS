"""
Student Performance Analytics System
-------------------------------------
A real-world analytics tool for schools/coaching institutes.
Uses NumPy to perform statistical analysis on multi-subject student marks.
Author: Meet C. Sukharamwala
"""

import numpy as np
from collections import Counter

# ---------------------------
# 1. DATA GENERATION
# ---------------------------
def generate_dataset(num_students=50, subjects=None, seed=42):
    """
    Creates a synthetic marks dataset using NumPy.
    Marks range between 0 and 100.
    
    Parameters:
        num_students (int): Number of students
        subjects (list): List of subject names
    
    Returns:
        tuple: (marks_array, subjects_list)
            marks_array: 2D NumPy array (students x subjects)
    """
    if subjects is None:
        subjects = ['Math', 'Science', 'English', 'Computer']
    
    rng = np.random.default_rng(seed)
    # Generate integer marks between 30 and 100 for realistic data
    marks = rng.integers(low=30, high=101, size=(num_students, len(subjects)))
    return marks, subjects


# ---------------------------
# 2. BASIC STATISTICAL HELPERS
# ---------------------------
def compute_mean(data, axis=None):
    """Calculate mean using NumPy."""
    return np.mean(data, axis=axis)

def compute_median(data, axis=None):
    """Calculate median using NumPy."""
    return np.median(data, axis=axis)

def compute_mode(data):
    """
    Calculate mode(s) safely. Handles multi-modal data and edge cases.
    Returns a list of mode values (or an empty list if no repeated values).
    """
    if data.size == 0:
        return []
    
    counts = Counter(data.flatten())
    max_freq = max(counts.values())
    """# If all values appear exactly once, there's no mode
    if max_freq == 1:
        return []
    
    modes = [value for value, freq in counts.items() if freq == max_freq]
    return modes"""

def compute_variance(data, axis=None):
    """Calculate population variance using NumPy."""
    return np.var(data, axis=axis)

def compute_std_deviation(data, axis=None):
    """Calculate population standard deviation using NumPy."""
    return np.std(data, axis=axis)


# ---------------------------
# 3. SUBJECT-WISE ANALYTICS
# ---------------------------
def subject_wise_analytics(marks, subjects):
    """
    Performs statistical analysis for each subject.
    
    Returns:
        dict: Subject name -> dictionary with mean, median, mode, variance, std_dev
    """
    subject_stats = {}
    for idx, subject in enumerate(subjects):
        subject_marks = marks[:, idx]
        subject_stats[subject] = {
            'mean': compute_mean(subject_marks),
            'median': compute_median(subject_marks),
            'mode': compute_mode(subject_marks),
            'variance': compute_variance(subject_marks),
            'std_dev': compute_std_deviation(subject_marks)
        }
    return subject_stats


# ---------------------------
# 4. STUDENT-WISE ANALYTICS
# ---------------------------
def student_wise_analytics(marks):
    """
    Calculates total marks and percentage for each student.
    
    Returns:
        numpy.ndarray: Array of shape (num_students, 2) where
                       column 0 = total marks, column 1 = percentage
    """
    total_marks = np.sum(marks, axis=1)
    max_possible = marks.shape[1] * 100  # each subject out of 100
    percentage = (total_marks / max_possible) * 100
    return np.column_stack((total_marks, percentage))


# ---------------------------
# 5. OVERALL CLASS PERFORMANCE
# ---------------------------
def class_overall_stats(marks):
    """
    Computes overall statistics across all students and subjects.
    
    Returns:
        dict: overall mean, median, mode, variance, std_dev
    """
    all_marks = marks.flatten()
    return {
        'mean': compute_mean(all_marks),
        'median': compute_median(all_marks),
        'mode': compute_mode(all_marks),
        'variance': compute_variance(all_marks),
        'std_dev': compute_std_deviation(all_marks)
    }


# ---------------------------
# 6. TOP/BOTTOM PERFORMERS & AVERAGE PERFORMER
# ---------------------------
def find_highest_scorer(marks, student_totals):
    """
    Returns index of student(s) with maximum total marks.
    """
    max_total = np.max(student_totals)
    highest_indices = np.where(student_totals == max_total)[0]
    return highest_indices, max_total

def find_lowest_scorer(marks, student_totals):
    """
    Returns index of student(s) with minimum total marks.
    """
    min_total = np.min(student_totals)
    lowest_indices = np.where(student_totals == min_total)[0]
    return lowest_indices, min_total

def find_average_performer(marks, student_totals):
    """
    Finds the student whose total marks are closest to the class mean total.
    Uses absolute difference to the mean.
    
    Returns:
        tuple: (student_index, student_total, mean_total)
    """
    mean_total = np.mean(student_totals)
    diffs = np.abs(student_totals - mean_total)
    closest_idx = np.argmin(diffs)
    return closest_idx, student_totals[closest_idx], mean_total


# ---------------------------
# 7. SUBJECT RANKING
# ---------------------------
def top_performing_subject(subject_stats):
    """Returns the subject with the highest mean mark."""
    means = {sub: stats['mean'] for sub, stats in subject_stats.items()}
    best = max(means, key=means.get)
    return best, means[best]

def weakest_subject(subject_stats):
    """Returns the subject with the lowest mean mark."""
    means = {sub: stats['mean'] for sub, stats in subject_stats.items()}
    weak = min(means, key=means.get)
    return weak, means[weak]


# ---------------------------
# 8. DISPLAY RESULTS (nicely formatted)
# ---------------------------
def display_results(marks, subjects, subject_stats, student_data, class_stats):
    """Prints a formatted analytics report."""
    num_students = marks.shape[0]
    print("=" * 60)
    print("          STUDENT PERFORMANCE ANALYTICS SYSTEM")
    print("=" * 60)
    
    # Subject-wise analytics
    print("\n--- SUBJECT-WISE ANALYTICS ---")
    for sub in subjects:
        stats = subject_stats[sub]
        modes = stats['mode'] if stats['mode'] else 'No mode (all unique)'
        print(f"\n{sub}:")
        print(f"  Mean:        {stats['mean']:.2f}")
        print(f"  Median:      {stats['median']:.2f}")
        print(f"  Mode:        {modes}")
        print(f"  Variance:    {stats['variance']:.2f}")
        print(f"  Std Dev:     {stats['std_dev']:.2f}")
    
    # Overall class performance
    print("\n--- OVERALL CLASS PERFORMANCE ---")
    print(f"  Mean:        {class_stats['mean']:.2f}")
    print(f"  Median:      {class_stats['median']:.2f}")
    modes_class = class_stats['mode'] if class_stats['mode'] else 'No mode'
    print(f"  Mode:        {modes_class}")
    print(f"  Variance:    {class_stats['variance']:.2f}")
    print(f"  Std Dev:     {class_stats['std_dev']:.2f}")
    
    # Top/Bottom performers
    totals = student_data[:, 0]
    high_idx, high_total = find_highest_scorer(marks, totals)
    low_idx, low_total = find_lowest_scorer(marks, totals)
    avg_idx, avg_total, mean_total = find_average_performer(marks, totals)
    
    print("\n--- PERFORMER HIGHLIGHTS ---")
    print(f"  Highest scorer(s): Student {high_idx + 1} with {high_total} marks")
    print(f"  Lowest scorer(s):  Student {low_idx + 1} with {low_total} marks")
    print(f"  Average performer: Student {avg_idx + 1} (Total: {avg_total:.1f}, Class Mean: {mean_total:.1f})")
    
    # Subject ranking
    best_sub, best_mean = top_performing_subject(subject_stats)
    weak_sub, weak_mean = weakest_subject(subject_stats)
    print(f"\n  Top-performing subject: {best_sub} (Mean: {best_mean:.2f})")
    print(f"  Weakest subject:        {weak_sub} (Mean: {weak_mean:.2f})")
    
    # Sample student-wise data (first 5 students)
    print("\n--- STUDENT-WISE SNAPSHOT (first 5) ---")
    for i in range(min(5, num_students)):
        print(f"  Student {i+1}: Total={totals[i]}, Percentage={student_data[i,1]:.1f}%")
    print("=" * 60)


# ---------------------------
# 9. MAIN EXECUTION
# ---------------------------
def main():
    try:
        # Configuration
        subjects_list = ['Math', 'Science', 'English', 'Computer']
        num_students = 50
        
        # Generate dataset
        marks, subjects = generate_dataset(num_students, subjects_list, seed=42)
        
        # Validate dataset
        if marks.size == 0:
            raise ValueError("Dataset is empty. Cannot perform analysis.")
        
        # Perform analyses
        sub_stats = subject_wise_analytics(marks, subjects)
        student_data = student_wise_analytics(marks)
        class_stats = class_overall_stats(marks)
        
        # Display results
        display_results(marks, subjects, sub_stats, student_data, class_stats)
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
