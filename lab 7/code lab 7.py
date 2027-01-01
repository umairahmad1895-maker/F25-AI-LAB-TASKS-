graph = {"Helpdesk": ["Admin Block", "Library", "Student Center"],
    "Admin Block": ["Helpdesk", "Registrar Office", "Accounts Office"],
    "Library": ["Helpdesk", "IT Lab"],
    "Student Center": ["Helpdesk", "Counseling Room"],
    "Registrar Office": ["Admin Block"],
    "Accounts Office": ["Admin Block"],
    "IT Lab": ["Library"],
    "Counseling Room": ["Student Center"]}

keywords = {"Registrar Office": ["registration", "register", "course", "enroll"],
    "Accounts Office": ["fee", "fees", "payment", "challan"],
    "IT Lab": ["wifi", "password", "computer", "internet"],
    "Library": ["book", "books", "library"],
    "Counseling Room": ["stress", "counseling", "advice"]}

replies = {"Registrar Office": "Take your student ID and ask about registration.",
    "Accounts Office": "Take your fee challan with you.",
    "IT Lab": "Ask the IT staff to help you.",
    "Library": "Show your student card to get a book.",
    "Counseling Room": "You can talk to a counselor there."}

def clean_text(text):
    text = text.lower()
    for mark in "?.,!":
        text = text.replace(mark, " ")
    return text.split()

def find_service(words):
    best = None
    best_score = 0
    for service in keywords:
        score = 0
        for word in words:
            if word in keywords[service]:
                score = score + 1
        if score > best_score:
            best = service
            best_score = score
    return best

def bfs(start, goal):
    queue = [[start]]
    visited = [start]
    while queue:
        path = queue.pop(0)
        node = path[-1]
        if node == goal:
            return path
        for next_node in graph[node]:
            if next_node not in visited:
                visited.append(next_node)
                queue.append(path + [next_node])
    return None

while True:
    query = input("\nAsk your question (or type exit): ")
    words = clean_text(query)

    if words == ["exit"]:
        print("Goodbye!")
        break

    service = find_service(words)

    if service is None:
        print("Sorry, I did not understand. Please visit the Helpdesk.")
    else:
        path = bfs("Helpdesk", service)
        print("Words:", words)
        print("Service:", service)
        print("Path:", " -> ".join(path))
        print("Reply:", replies[service])
        print("Note: This is only a simple guide, not official advice.")
