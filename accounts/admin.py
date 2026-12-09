from django.contrib import admin

from .models import Subscription


@admin.register(Subscription)
class SubscriptionAdmin(admin.ModelAdmin):
    list_display = ('user', 'plan', 'created_at')
    list_filter = ('plan',)
    search_fields = ('user__username',)
