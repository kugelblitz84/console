
import os


navigation_stack = []


def push(screen):
    os.system('cls' if os.name == 'nt' else 'clear')
    navigation_stack.append(screen)


def pop():
    os.system('cls' if os.name == 'nt' else 'clear')
    if navigation_stack:
        navigation_stack.pop()


def exit_app():
    navigation_stack.clear()


def run(initial_screen):
    push(initial_screen)
    while True:
        if not navigation_stack:
            return
        screen = navigation_stack[-1]
        screen()


