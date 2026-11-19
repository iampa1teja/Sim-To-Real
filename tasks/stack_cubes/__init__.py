from core.tasks.base import load_task_spec
from core.tasks.modes import ModeTask

TASK = ModeTask(load_task_spec("stack_cubes"))
