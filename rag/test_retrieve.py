from rag.retrieve import retrieve

retrieve("How many days do I have to request a refund?")

retrieve("What is the company pet policy?")

retrieve("What is the office dress code?")

retrieve("Do employees receive stock options or equity?")

retrieve("Can I cancel an order after it has shipped?")

retrieve("How long does express shipping take, and do you ship to PO boxes?")

retrieve("What's the refund window, and can I get an extension if I'm travelling?")

retrieve("What proof do I need to provide to get a refund?")

retrieve("How many paid sick days do employees get per year?")

retrieve("How long is customer personal data retained?")

retrieve("How much PTO do full-time employees accrue per month?")

retrieve("How long does standard shipping take?")


print("=== Answerable ===")
print(retrieve("How many days do I have to request a refund?"))

print("=== Unanswerable ===")
print(retrieve("What is the company pet policy?"))
