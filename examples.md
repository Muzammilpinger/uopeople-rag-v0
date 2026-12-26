# Example questions

Actual CLI outputs captured on 18 December 2026. Chunk citations were checked against the index.

## 1. Does transfer credit affect my GPA?

**Answer:** No, approved transfer credits do not affect your GPA; they add to earned credits without carrying a letter grade into UoPeople's CGPA.

**Found:** true  
**Sources:** `07_transfer_credits.md#0`

## 2. What is the minimum passing grade?

**Answer:** The ordinary minimum passing course grade is D-minus (corresponding to 60–62 percent and 0.67 grade points), though certain courses such as English Composition 1 (ENGL 0101) require at least 73 percent to pass.

**Found:** true  
**Sources:** `02_grading_scale.md#0`, `06_gpa_transcript.md#0`

## 3. Does withdrawing from a course affect my GPA?

**Answer:** No, a timely withdrawal does not change the term GPA or CGPA. Additionally, timely withdrawal notations are excluded from GPA calculation.

**Found:** true  
**Sources:** `03_course_drops_withdrawals.md#0`, `06_gpa_transcript.md#0`

## 4. When should I request a leave of absence?

**Answer:** Students who plan not to take classes next term need to submit an LOA application through the student portal by one week before that term starts. An LOA request cannot be submitted after the term begins. Additionally, students finishing degree requirements should request leave for upcoming terms until the university confers their degree.

**Found:** true  
**Sources:** `04_leave_of_absence.md#0`

## 5. Who invented the light bulb?

**Answer:** I don't know.

**Found:** false  
**Sources:** None (correct refusal; the documents cover university policies, not inventions).

## Project 2 offline verification

Actual current output: see [smoke_results.json](smoke_results.json) for two PDF answers, one grading-policy answer, and three refusals. The earlier examples above describe the original v0 Gemini runs, not newly executed live API calls.

## Project 2 live Gemini verification

[Live-generation outputs and sources](live_results.json) record 10 policy questions, two PDF questions and three refusal cases. All returned the expected supported answer or refusal in the final recorded run.
