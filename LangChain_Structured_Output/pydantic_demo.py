from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str = "Unknown"
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(default=0.0, ge=0.0, le=4.0, description="Cumulative Grade Point Average")  # cgpa should be between 0.0 and 4.0
    
new_student = {'age': '20', 'email':'durjoy@gmail.com', 'cgpa': 3.5} #this is a dictionary containing the data for a new student instance. The `name` field is not provided, so it will default to "Unknown".

student= Student(**new_student) #this is how you can create a new instance of the Student model using the data from an existing instance. The `dict()` method converts the existing instance into a dictionary, which is then unpacked into the constructor of the Student model to create a new instance.

print(student)

student_json = student.json() #this is how you can convert a Pydantic model instance into a JSON string. The `json()` method serializes the model instance into a JSON-formatted string, which can be useful for storing or transmitting the data in a standardized format.
print(student_json)
