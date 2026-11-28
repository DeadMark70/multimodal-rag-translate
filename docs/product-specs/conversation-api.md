# Conversation API

## User Outcomes

- List conversations for the current user.
- Create, read, update, and delete conversation records.
- Append messages to an existing conversation.
- V10 assistant messages can retain their public `v10_summary` in message
  metadata alongside their citations so the initial coverage audit can be reopened.

## Acceptance Notes

- Conversation metadata is the persistence seam for frontend restore behavior.
- Message persistence and conversation metadata updates must stay explicit and typed.
