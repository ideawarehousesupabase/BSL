from django.contrib import admin

from .models import ContactMessage


@admin.register(ContactMessage)
class ContactMessageAdmin(admin.ModelAdmin):
    list_display = ('created_at', 'user', 'email', 'message')
    search_fields = ('email', 'message', 'user__username')
    readonly_fields = ('user', 'email', 'message', 'created_at')
