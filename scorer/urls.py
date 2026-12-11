from django.urls import path

from . import views

urlpatterns = [
    path("", views.index, name="index"),
    path("compare/<slug:job>/<int:index>", views.compare_song, name="compare_song"),
]
